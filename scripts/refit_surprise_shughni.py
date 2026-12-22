"""Refit the validated Shughni setup on all overlap-cleaned Pamiri texts."""

import argparse
import gc
import json
import runpy
import time
from collections import defaultdict
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.evaluate_polygloss_new_set import MODEL_DIR, REVISION, WEIGHTS_SHA256, decode, prompt
from scripts.evaluate_shughni_polygloss_adapter import MAX_BYTES, input_row, joint_target, prepare, training_batches
from scripts.evaluate_shughni_polygloss_dictionary import (
    ARCHIVE, EVALUATOR_FILE, ROOT, SHUGHNI, SURPRISE, Generator, Sentence, corpus, dictionary, interpolate,
    pivot_available, read_csv, read_json, sha256, text_key, transcript_key,
)
from scripts.existing_set_data import Example
from scripts.export_surprise_shughni_adapter import ADAPTATION, previous_rows
from scripts.mac_training_ablation import fit
from scripts.merge_shughni_exports import EXPORT_NAME, RECORD_BOUNDARY, audit_overlap, parse_record
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import LocalByT5
from scripts.run_surprise_glossing import LANGUAGES, package

REFERENCE = ROOT / "experiments/surprise-shughni-adapter-export-20261211"


def expanded_corpus(directory):
    variants = defaultdict(dict)
    articles = {}
    hashes = {}
    for file in sorted(directory.glob("results-*.csv")):
        if not EXPORT_NAME.fullmatch(file.name):
            continue
        digest = sha256(file)
        records = file.read_text(encoding="utf-8-sig").strip("\n")
        if sha256(file) != digest:
            raise ValueError(f"Pamiri export changed during reading: {file.name}")
        hashes[file.name] = digest
        for raw in RECORD_BOUNDARY.split(records):
            title, metadata, sentence, _ = parse_record(raw)
            article = articles.setdefault(title, {"title": title, "metadata": metadata, "sentences": []})
            if article["metadata"] != metadata:
                raise ValueError(f"Conflicting article metadata: {title}")
            normalized = transcript_key(sentence["transcription"])
            if not normalized:
                raise ValueError(f"Empty transcript in {file.name}")
            identity = (title, tuple(sorted(sentence.items())))
            choices = variants[normalized]
            if identity not in choices:
                choices[identity] = (title, sentence)
                article["sentences"].append(sentence)
    audit = audit_overlap(articles.values())
    excluded = {article["title"] for split in audit.values() for article in split["articles"]}
    entries = [(title, row) for choices in variants.values() if len(choices) == 1
               for title, row in choices.values() if title not in excluded]
    return entries, sorted(excluded), {"raw_exports_sha256": hashes, "overlap": audit,
                                     "conflicting_transcript_keys": sum(len(choices) > 1 for choices in variants.values())}


def training_queries(training, entries, old_entries, pivots):
    by_id = {row["id"]: row for split in ("train", "heldout_texts") for row in pivots[split]}
    cached = {}
    for index, (_, row) in enumerate(old_entries):
        if pivot := by_id.get(f"pamiri_{index}"):
            cached[(transcript_key(row["transcription"]), row["translation"])] = pivot
    queries = []
    missing = []
    for sentence, _ in training:
        row = input_row(sentence.index, entries[sentence.index][1])
        key = (transcript_key(row["transcription"]), row["translation"])
        if pivot := cached.get(key):
            row.update({field: pivot[field] for field in ("translation", "metalanguage")})
        elif row["translation"].strip():
            missing.append(len(queries))
        queries.append(row)
    if missing:
        qwen = Generator(5, 8)
        for index, row in zip(missing, pivot_available(qwen, [queries[i] for i in missing]), strict=True):
            queries[index] = row
        torch = qwen.torch
        del qwen
        gc.collect()
        torch.mps.empty_cache()
    return queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--expanded-from", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.exists() or ROOT / "experiments" not in directory.parents:
        parser.error("Use a new directory under experiments")
    started = time.monotonic()

    control, _, _, _, evaluations, _ = prepare()
    old = read_json(ADAPTATION / "report.json")
    for name in ("predictions.json", "pivots.json"):
        if sha256(ADAPTATION / name) != old["artifact_sha256"][name]:
            raise ValueError(f"Changed development reference: {name}")
    if old["input_sha256"] != control["input_sha256"]:
        raise ValueError("The reference run and the cleaned corpus have different hashes")
    base = MODEL_DIR / "snapshots" / REVISION
    if sha256(base / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Changed PolyGloss weights")

    reference = read_json(args.reference / "report.json")
    prior_zip = args.reference / "surprise_submission.zip"
    if sha256(prior_zip) != reference["output_sha256"][prior_zip.name]:
        raise ValueError("Changed previous upload candidate")
    prior_rows = previous_rows(prior_zip)
    test_paths = {lang: SURPRISE / f"{lang}_test.csv" for lang in LANGUAGES}
    test = {lang: read_csv(path) for lang, path in test_paths.items()}
    checksums = {str(path.relative_to(ROOT)): sha256(path) for path in test_paths.values()}
    if checksums != reference["input_sha256"] or any(
        row["glosses"] or row["segmentation"] for rows in test.values() for row in rows
    ):
        raise ValueError("Expected the same unlabelled official test inputs")
    cut = len(test["sakha"])
    if [row["id"] for row in prior_rows] != [row["id"] for lang in LANGUAGES for row in test[lang]]:
        raise ValueError("The reference archive uses a different row order")

    dev = evaluations["official_dev"]
    old_entries, old_excluded = corpus(dev, test["shughni"])
    entries, excluded = old_entries, old_excluded
    parent_adapter = None
    input_audit = None
    if args.expanded_from:
        parent = read_json(args.expanded_from / "report.json")
        parent_adapter = args.expanded_from / "adapter"
        if sha256(parent_adapter / "adapter_model.safetensors") != parent["adapter_sha256"]:
            raise ValueError("Unexpected parent adapter")
        entries, excluded, input_audit = expanded_corpus(ARCHIVE.parent)
        if len(entries) <= len(old_entries) or not set(old_excluded) <= set(excluded):
            raise ValueError("The refreshed corpus is smaller or omits a known overlap")
    sentences = [Sentence(i, title, row["transcription"], row["segmentation"], row["glosses"])
                 for i, (title, row) in enumerate(entries)]
    lexicon, dictionary_info = dictionary(sentences)
    if not input_audit and (len({sentence.document for sentence in sentences}) != 93
                            or excluded != control["excluded_articles"]):
        raise ValueError("Unexpected cleaned corpus")
    training = [(sentence, target) for sentence in sentences if (target := joint_target(sentence))]
    pivots = read_json(ADAPTATION / "pivots.json")
    directory.mkdir()
    if input_audit:
        manifest_rows = "".join(json.dumps({"title": title, **row}, ensure_ascii=False) + "\n" for title, row in entries)
        (directory / "clean-corpus.jsonl").write_text(manifest_rows, encoding="utf-8")
        input_audit["clean_corpus_sha256"] = sha256(directory / "clean-corpus.jsonl")
        save_json(directory / "expanded-audit.json", input_audit)
    save_json(directory / "status.json", {"phase": "translation"})
    queries = training_queries(training, entries, old_entries, pivots)
    save_json(directory / "train-translations.json", [
        {key: row[key] for key in ("id", "translation", "metalanguage")} for row in queries
    ])
    examples, used = [], []
    for (sentence, target), row in zip(training, queries, strict=True):
        query = prompt(row)
        if max(len(query.encode()), len(target.encode())) <= MAX_BYTES:
            examples.append(Example(query, target, SHUGHNI))
            used.append(sentence)
    epochs = 2 if parent_adapter else old["training"]["epochs"]
    batch_size = old["training"]["batch_size"]
    batches = training_batches(examples, epochs, batch_size)
    save_json(directory / "train-index.json", [s.index for s in used])
    save_json(directory / "status.json", {"phase": "training", "steps": len(batches)})
    log(f"Shughni refit: {len(examples)} rows, {len(batches)} updates, {len(lexicon)} dictionary forms")
    inference = LocalByT5(directory, 10, base=base)
    adapter = directory / "adapter"
    fit_info = fit(inference, base, adapter, batches, initial_adapter=parent_adapter)

    dev_queries = [{**row, "translation": pivot["translation"], "metalanguage": pivot["metalanguage"]}
                   for row, pivot in zip(dev, pivots["official_dev"], strict=True)]
    dev_raw, _, _ = decode(directory, dev_queries, 12, 5, adapter=adapter)
    saved_dev = read_json(ADAPTATION / "predictions.json")["official_dev"]
    if saved_dev["rows"] != [row["id"] for row in dev]:
        raise ValueError("Development row order changed")
    dev_fallback = [row["transcription"] for row in dev]
    dict_only_dev = interpolate(dev, saved_dev["adapted_raw"], lexicon, dev_fallback)[0]["hybrid"]
    dev_answers = {"previous": saved_dev["predictions"]["adapted_hybrid"], "expanded_dictionary_only": dict_only_dev,
                   "refit": interpolate(dev, dev_raw, lexicon, dev_fallback)[0]["hybrid"]}
    if parent_adapter:
        dev_answers["parent"] = read_json(args.expanded_from / "dev-predictions.json")["refit"]
    scorer = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]
    scores = {name: scorer(answers, [row["glosses"] for row in dev]) for name, answers in dev_answers.items()}
    if scores["previous"] != old["evaluations"]["official_dev"]["sentences"]["adapted_hybrid"]:
        raise ValueError("Previous dev score did not reproduce")
    save_json(directory / "dev-predictions.json", dev_answers)
    log(f"Shughni official dev MER: { {name: round(value['MER'], 6) for name, value in scores.items()} }")

    qwen = Generator(5, 8)
    test_queries = pivot_available(qwen, test["shughni"])
    torch = qwen.torch
    del qwen
    gc.collect()
    torch.mps.empty_cache()
    raw, _, _ = decode(directory, test_queries, 12, 5, adapter=adapter)
    rows = test["shughni"]
    predictions, _, coverage = interpolate(rows, raw, lexicon, [row["transcription"] for row in rows])
    if any(len(gloss_string_to_word_glosses(answer)) != sum(bool(text_key(word)) for word in row["transcription"].split())
           for row, answer in zip(rows, predictions["hybrid"], strict=True)):
        raise ValueError("A predicted Shughni gloss count does not match the source")
    outputs = {
        "sakha": [{"prediction": row["glosses"]} for row in prior_rows[:cut]],
        "shughni": [{"prediction": answer} for answer in predictions["hybrid"]],
    }
    output_hashes = package(directory, test, outputs, dict.fromkeys(LANGUAGES, "prediction"), checksums)
    if previous_rows(directory / "surprise_submission.zip")[:cut] != prior_rows[:cut]:
        raise ValueError("The Sakha predictions changed")
    save_json(directory / "report.json", {
        "data_disclosure": "Pamiri Online used without prior organizer clearance", "excluded_texts": excluded,
        "input_sha256": checksums, "corpus_sha256": old["input_sha256"], "dictionary": dictionary_info,
        "training": {**fit_info, "epochs": epochs, "rows": len(used), "source_texts": len({s.document for s in used}),
                     "sampled_peak_mps_gib": inference.peak_bytes / 2**30,
                     "parent_adapter_sha256": sha256(parent_adapter / "adapter_model.safetensors") if parent_adapter else None},
        "expanded_audit_sha256": sha256(directory / "expanded-audit.json") if input_audit else None,
        "dev_metrics": scores, "dev_predictions_sha256": sha256(directory / "dev-predictions.json"),
        "coverage": coverage, "test_completed": sum(item["completed"] for item in raw),
        "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "previous_zip_sha256": sha256(prior_zip), "output_sha256": output_hashes,
        "elapsed_seconds": time.monotonic() - started, "reported_previous_codabench_mer": 0.50,
    })
    save_json(directory / "status.json", {"state": "completed"})


if __name__ == "__main__":
    main()
