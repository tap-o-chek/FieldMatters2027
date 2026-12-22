"""Build a new existing_set hybrid from weights and rows cleared by the stricter audit."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from glossing.igt import gloss_string_to_word_glosses

from scripts.compare_byt5_mac import WEIGHT_HASHES, sample_batches
from scripts.compare_existing_set_hybrids import accent_key, accent_lexicon
from scripts.evaluate_existing_set_context_morphology import alternatives, collect
from scripts.evaluate_new_set_external import overlap, transcript_key
from scripts.existing_set_data import LANGUAGES, Example, corpus_rows, evaluate, prepare, sha256, text_key
from scripts.export_existing_set import template, write_csv
from scripts.mac_training_ablation import fit, model_from_adapter
from scripts.run_existing_set import SEED, log, save_json
from scripts.run_new_set_byt5 import CACHE, LocalByT5, aligned_groups, prompt_for
from scripts.run_new_set_qwen import form_key

ROOT = Path(__file__).resolve().parents[1]


def cleaned(data, test):
    references = {name: defaultdict(set) for name in ("dev", "test")}
    for name, rows in (("dev", data.dev), ("test", test)):
        for row in rows:
            references[name][row["glottocode"]].add(transcript_key(row["transcription"]))
    keep, excluded = {}, []
    for item in data.target:
        source, _, translation = item.prompt.removeprefix(f"gloss {item.lang}: ").partition("\ntranslation: ")
        normalized = transcript_key(source)
        matches = {name: match for name, refs in references.items() if (match := overlap(normalized, refs[item.lang]))}
        signature = (item.lang, source.strip(), item.target, translation.strip())
        if matches:
            excluded.append({"language": item.lang, "normalized_source": normalized, "matches": matches})
        else:
            keep[signature] = item
    words = []
    dictionary = {lang: defaultdict(Counter) for lang in LANGUAGES}
    repaired = {lang: defaultdict(Counter) for lang in LANGUAGES}
    fields = ["glottocode", "transcription", "glosses", "segmentation", "translation"]
    unmatched = set(keep)
    for row in corpus_rows(ROOT / data.manifest["train"]["path"], fields):
        lang = row["glottocode"]
        sig = (lang, *((row[k] or "").strip() for k in ("transcription", "glosses", "translation")))
        if sig not in unmatched:
            continue
        unmatched.remove(sig)
        tokens = row["transcription"].split()
        counts = dictionary if len(tokens) == len(row["glosses"].split()) else repaired
        for i, gloss in aligned_groups(row).items():
            if len(gloss_string_to_word_glosses(gloss)) != 1:
                continue
            counts[lang][form_key(tokens[i])][gloss] += 1
            if len(gloss.encode()) < 96 and (query := prompt_for(row, tokens, i)):
                words.append(Example(query, gloss, lang))
    if unmatched:
        raise ValueError("Some approved source rows changed")
    forms = {lang: {word: min(options, key=lambda g: (-options[g], g))
                    for word, options in entries.items()} for lang, entries in dictionary.items()}
    for lang, entries in repaired.items():
        forms[lang].update({word: next(iter(options)) for word, options in entries.items()
                            if word not in forms[lang] and len(options) == 1})
    return replace(data, target=list(keep.values()), word=words, lexicon=forms), excluded


def fixed_and_missing(data, rows):
    folded = {lang: accent_lexicon(forms) for lang, forms in data.lexicon.items()}
    fixed, missing = [], []
    for i, row in enumerate(rows):
        lang = row["glottocode"]
        words = row["transcription"].split()
        answers = []
        for j, word in enumerate(words):
            gloss = data.lexicon[lang].get(form_key(word)) or folded[lang].get(accent_key(word))
            answers.append(gloss or word)
            if not gloss and text_key(word) and (query := prompt_for(row, words, j)):
                missing.append((i, j, query))
        fixed.append(answers)
    return fixed, missing


def word_predictions(inference, model, fixed, missing, name):
    for (i, j, _), guess in zip(missing, inference.generate(model, [item[2] for item in missing], name), strict=True):
        if guess:
            fixed[i][j] = guess
    return [" ".join(row) for row in fixed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.steps < 1 or directory.exists() or ROOT / "experiments" not in directory.parents:
        parser.error("Use a new directory under experiments and positive steps")
    original = prepare(ROOT, broad_limit=1, seed=SEED)
    source = ROOT / original.manifest["official_test"]["path"]
    encoding, newline, fields, test = template(source)
    data, excluded = cleaned(original, test)
    fixed, missing = fixed_and_missing(data, data.dev)
    lexical = [" ".join(row) for row in fixed]
    print("Clean rows", len(data.target), "word examples", len(data.word), "excluded", len(excluded),
          "lookup macro MER", evaluate(data, lexical)["macro_mer"], flush=True)
    if args.audit_only:
        return
    if sha256(CACHE / "pytorch_model.bin") != WEIGHT_HASHES["base"]:
        raise ValueError("Base model changed")
    models, contexts, frequency, training_controls = collect(data, test)
    edit = alternatives(data, models, contexts, frequency)

    directory.mkdir()
    save_json(directory / "exclusions.json", excluded)
    save_json(directory / "status.json", {"phase": "training", "steps": args.steps})
    batches = sample_batches(data.word, args.steps, 8, language_exponent=.65)
    inference = LocalByT5(directory, 38)
    adapter = directory / "adapter"
    training = fit(inference, CACHE, adapter, batches)
    model = model_from_adapter(inference, CACHE, adapter)
    dev_glosses = word_predictions(inference, model, fixed, missing, "clean_existing_dev")
    edits = [edit(row, gloss) for row, gloss in zip(data.dev, dev_glosses, strict=True)]
    variants = {"lookup": lexical, "word": dev_glosses,
                **{name: [record[name] for record in edits] for name in edits[0]}}
    metrics = {name: evaluate(data, answers) for name, answers in variants.items()}
    # Limit choice to three fixed policies. Context-only proposals remain diagnostic.
    primary = ("lookup", "word", "morphology", "morphology_then_near")
    picked = min(primary, key=lambda name: metrics[name]["macro_mer"])
    log(f"Clean existing_set: { {name: round(score['macro_mer'], 6) for name, score in metrics.items()} }, picked {picked}")
    save_json(directory / "dev-predictions.json", {"ids": [r["id"] for r in data.dev], "predictions": variants})

    fixed, pending = fixed_and_missing(data, test)
    outputs = ([" ".join(words) for words in fixed] if picked == "lookup"
               else word_predictions(inference, model, fixed, pending, "clean_existing_test"))
    if picked not in ("lookup", "word"):
        outputs = [edit(row, gloss)[picked] for row, gloss in zip(test, outputs, strict=True)]
    output = directory / "predictions.csv"
    write_csv(output, encoding, newline, fields, test, outputs)
    archive = directory / "existing_set_submission.zip"
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as zipped:
        zipped.writestr(ZipInfo(output.name), output.read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(archive) as zipped:
        if zipped.namelist() != [output.name] or zipped.testzip() is not None or zipped.read(output.name) != output.read_bytes():
            raise ValueError("Existing ZIP failed validation")
    save_json(directory / "report.json", {
        "training": {**training, "source_rows": len(data.target), "word_pairs": len(data.word),
                     "language_draws": Counter(item.lang for batch in batches for item in batch)},
        "clean_training_controls": training_controls, "input_manifest": data.manifest,
        "excluded": len(excluded), "metrics": metrics, "selected": picked,
        "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "output_sha256": {file.name: sha256(file) for file in (output, archive)},
        "test_rows": len(test), "sampled_peak_mps_gib": inference.peak_bytes / 2**30,
    })
    save_json(directory / "status.json", {"state": "completed"})


if __name__ == "__main__":
    main()
