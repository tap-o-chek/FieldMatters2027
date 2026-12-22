"""Evaluate clean Yakut lookup and frozen PolyGloss, then export surprise predictions."""

import argparse
import re
import runpy
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_glosslm_weights import audit, evaluation_inputs
from scripts.audit_new_set import EVALUATOR_FILE, GLOSSLM, OFFICIAL, POLYGLOSS, ROOT
from scripts.compare_existing_set_hybrids import word_positions
from scripts.evaluate_polygloss_new_set import MODEL, REVISION, WEIGHTS_SHA256, decode, glosses_only, projected_glosses
from scripts.existing_set_data import TEXT_COLUMNS, corpus_rows, read_csv, sha256, text_key
from scripts.export_existing_set import template, write_csv
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import aligned_groups

SURPRISE = OFFICIAL / "data/surprise"
LANGUAGES = ("sakha", "shughni")
SAKHA = "yaku1245"
LETTERS = str.maketrans({"а": "a", "б": "b", "в": "v", "г": "g", "ҕ": "ɣ", "д": "d", "е": "e", "ё": "jo",
                         "ж": "ž", "з": "z", "и": "i", "й": "j", "к": "k", "л": "l", "м": "m", "н": "n",
                         "ҥ": "ŋ", "о": "o", "ө": "ö", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
                         "ү": "ü", "ф": "f", "х": "x", "һ": "h", "ц": "c", "ч": "č", "ш": "š", "щ": "šč",
                         "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "ju", "я": "ja"})
ALIASES = str.maketrans({"ɯ": "y", "ï": "y", "ı": "y", "ʁ": "ɣ", "ğ": "ɣ", "œ": "ö", "ə": "e",
                         "ñ": "nj", "ń": "nj", "ɲ": "nj", "ɟ": "dj", "ǰ": "j"})
PARTS = re.compile(r"[-=]")


def romanize(text):
    return text.casefold().replace("дь", "dj").replace("нь", "nj").translate(LETTERS)


def key(text):
    return text_key(romanize(text).translate(ALIASES))


def training_data(dev, test):
    held = {key(row["transcription"]) for row in dev + test}
    held_long = [text for text in held if len(text) >= 12]
    sources = [(POLYGLOSS / "train-00000-of-00001.parquet", "segmentation"), (GLOSSLM, "is_segmented")]
    seen, rows, audit = set(), [], Counter()
    for path, extra in sources:
        for row in corpus_rows(path, [*TEXT_COLUMNS, "glosses", "translation", "metalanguage", extra]):
            if row["glottocode"] != SAKHA or (row.get("is_segmented") or "").casefold() == "yes":
                continue
            transcript = key(row["transcription"] or "")
            if not transcript or not (row["glosses"] or "").strip():
                audit["empty"] += 1
            elif transcript in held:
                audit["exact_overlap"] += 1
            elif len(transcript) >= 12 and any(
                    2 * min(len(transcript), len(s)) / (len(transcript) + len(s)) >= .92
                    and SequenceMatcher(None, transcript, s, autojunk=False).ratio() >= .92 for s in held_long):
                audit["near_overlap"] += 1
            elif transcript in seen:
                audit["duplicates"] += 1
            else:
                seen.add(transcript)
                rows.append(row)
                audit[f"kept_{path.parents[1].name}"] += 1
    return rows, {"sentences": len(rows), "exclusions_and_sources": audit,
                  "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path, _ in sources}}


def build_lexicon(rows):
    words, stems, suffixes = defaultdict(Counter), defaultdict(set), defaultdict(lambda: defaultdict(set))
    for row in rows:
        tokens = row["transcription"].split()
        segments = (row.get("segmentation") or "").split()
        for i, gloss in aligned_groups(row).items():
            surface = key(tokens[i])
            if not surface or len(gloss_string_to_word_glosses(gloss)) != 1:
                continue
            words[surface][gloss] += 1
            if len(segments) != len(tokens):
                continue
            parts = [key(p) for p in PARTS.split(segments[i])]
            labels = PARTS.split(gloss)
            if len(parts) != len(labels) or not all(parts) or "".join(parts) != surface:
                continue
            stems[parts[0]].add(labels[0])
            if len(parts) > 1:
                suffix = "".join(parts[1:])
                suffixes[suffix][gloss[len(labels[0]):]].add(parts[0])
    lexicon = {form: min(count, key=lambda gloss: (-count[gloss], gloss)) for form, count in words.items()}
    unambiguous_suffixes = {form: next(iter(analyses)) for form, analyses in suffixes.items()
                            if len(analyses) == 1 and len(next(iter(analyses.values()))) >= 2}
    unambiguous_stems = {form: next(iter(labels)) for form, labels in stems.items() if len(labels) == 1}
    return lexicon, unambiguous_stems, unambiguous_suffixes


def morphology(form, stems, suffixes):
    variants = {f"{stems[form[:i]]}{suffixes[form[i:]]}" for i in range(2, len(form))
                if form[:i] in stems and form[i:] in suffixes}
    return next(iter(variants)) if len(variants) == 1 else None


def queries_for(rows):
    return [{**row, "transcription": romanize(row["transcription"])} if row["glottocode"] == SAKHA else row
            for row in rows]


def variants(row, query, generated, lexicon, stems, suffixes):
    words = row["transcription"].split()
    yakut = row["glottocode"] == SAKHA
    raw = generated["raw"]
    plain = glosses_only(raw)
    copy = " ".join(words)
    if not generated["completed"] or not gloss_string_to_word_glosses(plain):
        plain = copy
    indexed = projected_glosses(query["transcription"].split(), raw) if generated["completed"] else {}
    dictionary = [lexicon.get(key(word)) if yakut else None for word in words]
    stemmed = [morphology(key(word), stems, suffixes) if yakut and not known else None
               for word, known in zip(words, dictionary, strict=True)]
    return {"copy": copy, "polygloss": plain,
            "lookup": " ".join(k or w for k, w in zip(dictionary, words, strict=True)),
            "lookup_and_morphology": " ".join(k or m or w for k, m, w in zip(dictionary, stemmed, words, strict=True)),
            "lookup_and_polygloss": " ".join(k or indexed.get(i) or w
                                           for i, (k, w) in enumerate(zip(dictionary, words, strict=True))),
            "lookup_morphology_and_polygloss": " ".join(k or m or indexed.get(i) or w
                for i, (k, m, w) in enumerate(zip(dictionary, stemmed, words, strict=True)))}


def package(directory, test, outputs, selected, inputs):
    paths = [SURPRISE / f"{language}_test.csv" for language in LANGUAGES]
    specifications = [template(path) for path in paths]
    encoding, newline, fields, _ = specifications[0]
    if any(spec[2] != fields for spec in specifications):
        raise ValueError("The surprise templates use different CSV columns")
    if any(sha256(path) != inputs[str(path.relative_to(ROOT))] for path in paths):
        raise ValueError("The surprise test template changed during decoding")
    merged_rows, merged_predictions = [], []
    for language, spec in zip(LANGUAGES, specifications, strict=True):
        source_encoding, source_newline, _, rows = spec
        if rows != test[language]:
            raise ValueError(f"Input rows changed for {language}")
        predictions = [record[selected[language]] for record in outputs[language]]
        if not all(gloss_string_to_word_glosses(gloss) for gloss in predictions):
            raise ValueError(f"Unscorable predictions for {language}")
        write_csv(directory / f"{language}_predictions.csv", source_encoding, source_newline, fields, rows, predictions)
        merged_rows.extend(rows)
        merged_predictions.extend(predictions)
    if len({(row["glottocode"], row["id"]) for row in merged_rows}) != 194:
        raise ValueError("Expected 194 unique test rows across the two surprise languages")
    combined = directory / "predictions.csv"
    write_csv(combined, encoding, newline, fields, merged_rows, merged_predictions)
    payload = combined.read_bytes()
    archive = directory / "surprise_submission.zip"
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as zip_file:
        zip_file.writestr(ZipInfo("predictions.csv"), payload, compress_type=ZIP_DEFLATED)
    with ZipFile(archive) as zip_file:
        if zip_file.testzip() is not None or zip_file.namelist() != ["predictions.csv"]:
            raise ValueError("Invalid surprise ZIP")
        if zip_file.read("predictions.csv") != payload:
            raise ValueError("Surprise ZIP content differs from the validated CSV")
    return {path.name: sha256(path) for path in (combined, archive)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, default=10)
    args = parser.parse_args()
    directory = args.directory.resolve()
    experiments = ROOT / "experiments"
    if args.minutes < 1 or directory == experiments or not directory.is_relative_to(experiments):
        parser.error("Use a positive time limit and a new directory under experiments")
    queries, hashes = evaluation_inputs()
    surprise_queries = {name: rows for name, rows in queries.items() if name.startswith(("sakha_", "shughni_"))}
    overlap = audit(POLYGLOSS / "train-00000-of-00001.parquet", surprise_queries)["overlap"]
    for language in LANGUAGES:
        for split in ("dev", "test"):
            name = f"{language}_{split}"
            check = overlap[name]
            if check["rows"] != len(queries[name]) or check["same_code"] or check["other_code_only"]:
                raise ValueError(f"Expected an audited exact-overlap-free surprise split: {name}")
    dev = {language: read_csv(SURPRISE / f"dev_{language}.csv") for language in LANGUAGES}
    test = {language: read_csv(SURPRISE / f"{language}_test.csv") for language in LANGUAGES}
    rows, training_audit = training_data(dev["sakha"], test["sakha"])
    if any(training_audit["exclusions_and_sources"].get(name, 0) for name in ("exact_overlap", "near_overlap")):
        raise ValueError("Review the Sakha overlap audit before using the published weights")
    lexicon, stems, suffixes = build_lexicon(rows)
    directory.mkdir()
    scorer = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]

    dev_rows = [row for language in LANGUAGES for row in dev[language]]
    dev_queries = queries_for(dev_rows)
    raw_dev, _, dev_peak = decode(directory, dev_queries, 4, args.minutes)
    dev_predictions = [variants(r, q, g, lexicon, stems, suffixes)
                       for r, q, g in zip(dev_rows, dev_queries, raw_dev, strict=True)]
    metrics, selected = {}, {}
    for i, language in enumerate(LANGUAGES):
        found = dev_predictions[2*i:2*i + 2]
        gold = [row["glosses"] for row in dev[language]]
        metrics[language] = {name: scorer([row[name] for row in found], gold) for name in found[0]}
        selected[language] = min(metrics[language], key=lambda name: metrics[language][name]["MER"])
        log(f"{language} selected {selected[language]}, dev MER {metrics[language][selected[language]]['MER']:.6f}")
    save_json(directory / "dev-predictions.json", dev_predictions)

    test_rows = [row for language in LANGUAGES for row in test[language]]
    test_queries = queries_for(test_rows)
    raw_test, _, test_peak = decode(directory, test_queries, 12, args.minutes)
    tests = [variants(r, q, g, lexicon, stems, suffixes) for r, q, g in zip(test_rows, test_queries, raw_test, strict=True)]
    cut = len(test["sakha"])
    hashes_out = package(directory, test, {"sakha": tests[:cut], "shughni": tests[cut:]}, selected, hashes)
    save_json(directory / "report.json", {"model": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA256,
                                          "selected": selected, "dev_metrics": metrics, "training_audit": training_audit,
                                          "lookup_forms": len(lexicon), "stems": len(stems), "suffixes": len(suffixes),
                                          "official_input_sha256": hashes, "exact_overlap": overlap,
                                          "sampled_peak_mps_gib": max(dev_peak, test_peak), "zip_order": list(LANGUAGES),
                                          "output_sha256": hashes_out})
    save_json(directory / "status.json", {"state": "completed", "test_rows": len(test_rows)})
    log("Verified surprise ZIP with 194 rows")


if __name__ == "__main__":
    main()
