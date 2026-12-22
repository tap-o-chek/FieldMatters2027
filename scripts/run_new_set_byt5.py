"""Train ByT5-base on audited new_set word/gloss pairs and compare against lookup."""

import argparse
import json
import time
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import LANGUAGES, ROOT, TEST_FILE, count_forms, load_data
from scripts.compare_byt5_mac import LEARNING_RATE, LORA_RANK, MODELS, WEIGHT_HASHES, sample_batches
from scripts.compare_existing_set_hybrids import accent_key, accent_lexicon, word_positions
from scripts.existing_set_data import MAX_INPUT, Example, sha256, text_key, word_prompt
from scripts.mac_decode_ablation import MacInference
from scripts.mac_training_ablation import fit, model_from_adapter
from scripts.run_existing_set import SEED, log, save_json
from scripts.run_new_set_qwen import evaluate, form_key, package_predictions

CACHE = ROOT / "experiments/.byt5-cache/models--google--byt5-base/snapshots" / MODELS["base"]
MODEL = "google/byt5-base"


def aligned_groups(row):
    source, gloss = row["transcription"].split(), row["glosses"].split()
    positions = word_positions(source)
    if len(source) == len(gloss):
        return {j: gloss[j] for j in positions}

    segmentation = (row.get("segmentation") or "").split()
    segments = [segmentation[j] for j in word_positions(segmentation)]
    groups = [gloss[j] for j in word_positions(gloss)]
    if len(positions) != len(segments) or len(segments) != len(groups):
        return {}
    if any(text_key(source[j]) != text_key(segment) for j, segment in zip(positions, segments, strict=True)):
        return {}
    return dict(zip(positions, groups, strict=True))


def prompt_for(row, words, index):
    translation = (row.get("translation") or "").encode()[:160].decode(errors="ignore")
    context = {"glottocode": row["glottocode"], "translation": translation}
    for width in (16, 6, 0):
        prompt = word_prompt(context, " ".join(words[max(0, index - width):index]), words[index],
                             " ".join(words[index + 1:index + width + 1]))
        if len(prompt.encode()) < MAX_INPUT:
            return prompt
    return None


def prepare_examples(train_rows, strict_forms):
    repairs = defaultdict(lambda: defaultdict(Counter))
    pairs = []
    direct, repaired = Counter(), Counter()
    for (language, _), row in train_rows.items():
        source = row["transcription"].split()
        groups = aligned_groups(row)
        mismatch = len(source) != len(row["glosses"].split())
        for index, gloss in groups.items():
            if mismatch:
                repairs[language][form_key(source[index])][gloss] += 1
            prompt = prompt_for(row, source, index)
            if prompt and len(gloss.encode()) < 96 and len(gloss_string_to_word_glosses(gloss)) == 1:
                pairs.append(Example(prompt, gloss, language))
                (repaired if mismatch else direct)[language] += 1

    exact = {language: {word: min(options, key=lambda tag: (-options[tag], tag))
                        for word, options in forms.items()} for language, forms in strict_forms.items()}
    additions = Counter()
    for language, forms in repairs.items():
        for word, options in forms.items():
            if word not in exact[language] and len(options) == 1:
                exact[language][word] = next(iter(options))
                additions[language] += 1
    folded = {language: accent_lexicon(forms) for language, forms in exact.items()}
    return pairs, exact, folded, {"direct_pairs": direct, "recovered_pairs": repaired, "lexicon_additions": additions}


def prepare_output(rows, exact, folded, trained_languages):
    outputs, pending = [], []
    counts = {language: Counter() for language in LANGUAGES}
    for i, row in enumerate(rows):
        lang = row["glottocode"]
        words = row["transcription"].split()
        baseline = [exact[lang].get(form_key(word)) or folded[lang].get(accent_key(word)) or word for word in words]
        outputs.append(baseline)
        for j in word_positions(words):
            word = words[j]
            if form_key(word) in exact[lang] or accent_key(word) in folded[lang]:
                counts[lang]["dictionary"] += 1
            elif lang in trained_languages and (prompt := prompt_for(row, words, j)):
                counts[lang]["requested"] += 1
                pending.append((i, j, prompt))
            else:
                counts[lang]["surface_fallback"] += 1
    return outputs, pending, counts


def apply_model(inf, model, rows, outputs, pending, counts, phase):
    log(f"{phase}: {len(rows)} rows, {len(pending)} dictionary misses with supervised coverage")
    guesses = inf.generate(model, [prompt for _, _, prompt in pending], phase)
    for (i, j, _), guess in zip(pending, guesses, strict=True):
        counts[rows[i]["glottocode"]]["accepted" if guess else "surface_fallback"] += 1
        if guess:
            outputs[i][j] = guess
    return [" ".join(tokens) for tokens in outputs]


def unknown_accuracy(rows, pending, predictions):
    counts = {language: Counter() for language in LANGUAGES}
    reference = [aligned_groups(row) for row in rows]
    predictions = [line.split() for line in predictions]
    for i, j, _ in pending:
        gold = gloss_string_to_word_glosses(reference[i].get(j, ""))
        if len(gold) == 1:
            lang = rows[i]["glottocode"]
            counts[lang]["scorable"] += 1
            counts[lang]["byt5_exact"] += gloss_string_to_word_glosses(predictions[i][j]) == gold
            surface = rows[i]["transcription"].split()[j]
            counts[lang]["copy_exact"] += gloss_string_to_word_glosses(surface) == gold
    return counts


class LocalByT5(MacInference):
    def __init__(self, directory, minutes, *, base=CACHE):
        super().__init__(directory, minutes, base=base)
        self.peak_bytes = 0

    def guard(self):
        super().guard()
        self.peak_bytes = max(self.peak_bytes, self.torch.mps.driver_allocated_memory())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--minutes", type=int, default=45)
    parser.add_argument("--language-exponent", type=float, default=0.5,
                        help="Weight each language by its number of training pairs raised to this power")
    parser.add_argument("--dev-only", action="store_true", help="Stop after saving the development evaluation")
    parser.add_argument("--strict-clean", action="store_true",
                        help="Start from local inputs and filter exact and near matches with dev and test.")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if min(args.steps, args.batch_size, args.minutes) < 1 or not directory.is_relative_to(ROOT / "experiments"):
        parser.error("Use positive limits and a new directory under experiments")
    if not 0 <= args.language_exponent <= 1:
        parser.error("The language exponent must be between 0 and 1")
    directory.mkdir()
    started = time.monotonic()
    dev, test, train_rows, _, files = load_data()
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in files}
    if args.strict_clean:
        from scripts.run_new_set_joint import clean_train

        train_rows, exclusions = clean_train(train_rows, dev, test)
        save_json(directory / "exclusions.json", exclusions)
    else:
        audit = json.loads((ROOT / "experiments/new-set-audit-20261209.json").read_text())
        if inputs != audit["input_sha256"]:
            raise ValueError("Inputs differ from the new_set audit")
    if sha256(CACHE / "pytorch_model.bin") != WEIGHT_HASHES["base"]:
        raise ValueError("The cached ByT5-base weights differ from the pinned checkpoint")

    pairs, exact, folded, alignment = prepare_examples(train_rows, count_forms(train_rows))
    trained_languages = {example.lang for example in pairs}
    batches = sample_batches(pairs, args.steps, args.batch_size, language_exponent=args.language_exponent)
    base_dev, dev_pending, dev_counts = prepare_output(dev, exact, folded, trained_languages)
    baseline = [" ".join(tokens) for tokens in base_dev]
    metrics = {"improved_lookup": evaluate(dev, baseline)}
    if not args.strict_clean and abs(metrics["improved_lookup"]["macro_mer"] - 0.8557765373729624) > 1e-6:
        raise ValueError(f"Improved lookup differs from the CPU diagnostic: {metrics['improved_lookup']['macro_mer']}")
    report = {"input_sha256": inputs, "model": MODEL, "revision": MODELS["base"],
              "base_sha256": WEIGHT_HASHES["base"], "device": "mps", "dtype": "bfloat16",
              "versions": {name: version(name) for name in ("torch", "transformers", "peft", "glossing")},
              "alignment": alignment, "train_examples": Counter(ex.lang for ex in pairs),
              "training_draws": Counter(ex.lang for batch in batches for ex in batch),
              "settings": {"steps": args.steps, "batch_size": args.batch_size, "seed": SEED,
                           "learning_rate": LEARNING_RATE, "lora_rank": LORA_RANK,
                           "language_exponent": args.language_exponent,
                           "strict_clean": args.strict_clean}, "metrics": metrics}
    save_json(directory / "dev-report.json", report)
    log(f"Verified inputs; {len(pairs)} supervised word pairs; lookup MER {metrics['improved_lookup']['macro_mer']:.6f}")
    inf = LocalByT5(directory, args.minutes)
    adapter = directory / "adapter"
    report["training"] = fit(inf, CACHE, adapter, batches)
    report["adapter_sha256"] = sha256(adapter / "adapter_model.safetensors")
    model = model_from_adapter(inf, CACHE, adapter)
    predictions = apply_model(inf, model, dev, base_dev, dev_pending, dev_counts, "dev_word_glosses")
    metrics["lookup_plus_byt5"] = evaluate(dev, predictions)
    report["generation_dev"] = dev_counts
    report["unknown_word_dev"] = unknown_accuracy(dev, dev_pending, predictions)
    report["selected"] = min(metrics, key=lambda name: metrics[name]["macro_mer"])
    report["sampled_peak_mps_driver_gib"] = inf.peak_bytes / 2**30
    report["elapsed_seconds"] = time.monotonic() - started
    save_json(directory / "dev-report.json", report)
    save_json(directory / "dev-predictions.json", {"improved_lookup": baseline, "lookup_plus_byt5": predictions})
    log(f"ByT5 hybrid dev macro MER {metrics['lookup_plus_byt5']['macro_mer']:.6f}; selected {report['selected']}")

    if args.dev_only:
        save_json(directory / "status.json", {"state": "completed", "selected": report["selected"], "split": "dev"})
        return

    use_model = report["selected"] == "lookup_plus_byt5"
    fixed, pending, counts = prepare_output(test, exact, folded, trained_languages if use_model else set())
    predictions = (apply_model(inf, model, test, fixed, pending, counts, "test_word_glosses")
                   if use_model else [" ".join(tokens) for tokens in fixed])
    if sha256(TEST_FILE) != inputs[str(TEST_FILE.relative_to(ROOT))]:
        raise ValueError("Official test template changed during the run")
    hashes = package_predictions(directory, test, predictions)
    save_json(directory / "manifest.json", {"selected_by_dev_mer": report["selected"], "files_sha256": hashes,
                                            "test_rows": len(test), "languages": Counter(r["glottocode"] for r in test),
                                            "export_model": MODEL if use_model else None, "coverage": counts,
                                            "sampled_peak_mps_driver_gib": inf.peak_bytes / 2**30,
                                            "elapsed_seconds": time.monotonic() - started})
    save_json(directory / "status.json", {"state": "completed", "selected": report["selected"]})
    log(f"Verified CSV and ZIP for {len(test)} rows")


if __name__ == "__main__":
    main()
