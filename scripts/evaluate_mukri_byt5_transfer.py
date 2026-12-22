"""Measure Central Kurdish adapter training on the two official Mukri dev rows."""

import argparse
import runpy
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from scripts.audit_glosslm_weights import evaluation_inputs
from scripts.audit_new_set import EVALUATOR_FILE, GLOSSLM, PHASE2, POLYGLOSS, ROOT
from scripts.compare_byt5_mac import LEARNING_RATE, WEIGHT_HASHES, sample_batches
from scripts.existing_set_data import TEXT_COLUMNS, corpus_rows, read_csv, sha256, text_key
from scripts.mac_decode_ablation import read_json
from scripts.mac_training_ablation import fit, model_from_adapter
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import CACHE, MODEL, LocalByT5, apply_model, prepare_examples, prepare_output

CENTRAL = "cent1972"
MUKRI = "mukr1239"
NEAR_THRESHOLD = 0.92
NEAR_MIN_LENGTH = 12


def identity(row):
    return row["source"], row["id"]


def transfer_data():
    queries, hashes = evaluation_inputs()
    blocked_text = {text for rows in queries.values() for _, text in rows if text}
    blocked_ids = {identity(row) for path in hashes for row in read_csv(ROOT / path) if all(identity(row))}
    nearby = [text for split in ("new_dev", "new_test") for lang, text in queries[split]
              if lang == MUKRI and len(text) >= NEAR_MIN_LENGTH]
    for split in ("dev", "test"):
        path = POLYGLOSS / f"{split}-00000-of-00001.parquet"
        hashes[str(path.relative_to(ROOT))] = sha256(path)
        for row in corpus_rows(path, list(TEXT_COLUMNS)):
            if text := text_key(row["transcription"]):
                blocked_text.add(text)
            if all(identity(row)):
                blocked_ids.add(identity(row))

    sources = [("PolyGloss", POLYGLOSS / "train-00000-of-00001.parquet", "segmentation"),
               ("GlossLM", GLOSSLM, "is_segmented")]
    rows, inventories, records = {}, {}, []
    for name, path, extra in sources:
        hashes[str(path.relative_to(ROOT))] = sha256(path)
        stats = inventories[name] = Counter()
        for row in corpus_rows(path, [*TEXT_COLUMNS, "glosses", "translation", extra]):
            if row["glottocode"] != CENTRAL or (row.get("is_segmented") or "").casefold() == "yes":
                continue
            stats["unsegmented"] += 1
            text = text_key(row["transcription"])
            key = (CENTRAL, text)
            if not text or not (row["glosses"] or "").strip():
                stats["empty"] += 1
            elif text in blocked_text or identity(row) in blocked_ids:
                stats["heldout_match"] += 1
            elif len(text) >= NEAR_MIN_LENGTH and any(
                    SequenceMatcher(None, text, other, autojunk=False).ratio() >= NEAR_THRESHOLD for other in nearby):
                stats["mukri_near_match"] += 1
            elif key in rows:
                stats["duplicate"] += 1
            else:
                rows[key] = row
                stats["included"] += 1
                records.append({"corpus": name, "source": row["source"], "id": row["id"], "glottocode": CENTRAL})

    pairs, _, _, alignment = prepare_examples(rows, {CENTRAL: {}})
    if not pairs:
        raise ValueError("There are no eligible Central Kurdish training pairs")
    hashes[str(EVALUATOR_FILE.relative_to(ROOT))] = sha256(EVALUATOR_FILE)
    return pairs, {"sentences": len(rows), "word_pairs": len(pairs), "alignment": alignment,
                   "near_match_threshold": NEAR_THRESHOLD, "near_match_min_chars": NEAR_MIN_LENGTH,
                   "inventories": inventories, "included_rows": records}, hashes


def predict(inference, folder, rows, pending, prefix):
    model = model_from_adapter(inference, CACHE, folder)
    predictions, counts = {}, {}
    for code, name in ((MUKRI, "mukri_prompt"), (CENTRAL, "central_kurdish_prompt")):
        variant = f"{prefix}_{name}"
        requests = [(i, j, prompt.replace(f"gloss word {MUKRI}:", f"gloss word {code}:", 1))
                    for i, j, prompt in pending]
        output = [row["transcription"].split() for row in rows]
        stats = {MUKRI: Counter(requested=len(requests))}
        predictions[variant] = apply_model(inference, model, rows, output, requests, stats, variant)
        counts[variant] = stats[MUKRI]
    del model
    inference.clean()
    return predictions, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial_run", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--minutes", type=int, default=10)
    args = parser.parse_args()
    initial_run, directory = args.initial_run.resolve(), args.directory.resolve()
    experiments = ROOT / "experiments"
    if (min(args.steps, args.batch_size, args.minutes) < 1 or directory == experiments
            or not all(path.is_relative_to(experiments) for path in (initial_run, directory))):
        parser.error("Use positive limits and an initial run and a new directory under experiments")

    initial = read_json(initial_run / "dev-report.json")
    adapter = initial_run / "adapter"
    weights = sha256(CACHE / "pytorch_model.bin")
    if (read_json(initial_run / "status.json").get("state") != "completed" or initial["model"] != MODEL
            or weights != WEIGHT_HASHES["base"] or initial["base_sha256"] != weights
            or sha256(adapter / "adapter_model.safetensors") != initial["adapter_sha256"]):
        raise ValueError("Initial checkpoint or base weights differ from the completed run")

    pairs, source, hashes = transfer_data()
    if any(initial["input_sha256"][key] != digest for key, digest in hashes.items() if key in initial["input_sha256"]):
        raise ValueError("The frozen new-set inputs changed")
    dev = [row for path in sorted(PHASE2.glob("*/dev_*.csv")) for row in read_csv(path)]
    indices = [i for i, row in enumerate(dev) if row["glottocode"] == MUKRI]
    rows = [dev[i] for i in indices]
    if len(dev) != 752 or len(rows) != 2 or initial["train_examples"].get(MUKRI, 0):
        raise ValueError("Expected the official Mukri dev subset of a run with zero Mukri training pairs")
    outputs, pending, _ = prepare_output(rows, {MUKRI: {}}, {MUKRI: {}}, {MUKRI})
    copy = [" ".join(tokens) for tokens in outputs]
    archived = read_json(initial_run / "dev-predictions.json")["lookup_plus_byt5"]
    if len(archived) != len(dev) or copy != [archived[i] for i in indices]:
        raise ValueError("Copy control differs from the balanced full-dev predictions")

    directory.mkdir()
    started = time.monotonic()
    log(f"Audited {source['sentences']} Central Kurdish sentences and {len(pairs)} word pairs; Mukri dev {len(rows)} rows")
    inference = LocalByT5(directory, args.minutes)
    before, counts_before = predict(inference, adapter, rows, pending, "before")
    batches = sample_batches(pairs, args.steps, args.batch_size)
    target = directory / "central-kurdish-adapter"
    training = fit(inference, CACHE, target, batches, initial_adapter=adapter)
    after, counts_after = predict(inference, target, rows, pending, "after")

    scorer = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]
    predictions = {"copy": copy, **before, **after}
    gold = [row["glosses"] for row in rows]
    metrics = {name: scorer(answers, gold) for name, answers in predictions.items()}
    if metrics["copy"]["MER"] != initial["metrics"]["lookup_plus_byt5"]["languages"][MUKRI]["MER"]:
        raise ValueError("The copy baseline MER did not reproduce")
    save_json(directory / "dev-predictions.json", {"rows": [{"index": i, "id": row["id"], "glottocode": MUKRI}
                                                            for i, row in zip(indices, rows, strict=True)],
                                                   "predictions": predictions})
    save_json(directory / "report.json", {"split": "dev", "evaluation_language": MUKRI, "rows": len(rows),
                                          "model": MODEL, "base_sha256": weights, "device": "mps", "dtype": "bfloat16",
                                          "initial_run": str(initial_run.relative_to(ROOT)),
                                          "initial_adapter_sha256": initial["adapter_sha256"],
                                          "trained_adapter_sha256": sha256(target / "adapter_model.safetensors"),
                                          "predictions_sha256": sha256(directory / "dev-predictions.json"),
                                          "input_sha256": hashes, "eligible_training_data": source,
                                          "training": {**training, "learning_rate": LEARNING_RATE},
                                          "generation": {**counts_before, **counts_after}, "metrics": metrics,
                                          "sampled_peak_mps_driver_gib": inference.peak_bytes / 2**30,
                                          "elapsed_seconds": time.monotonic() - started})
    save_json(directory / "status.json", {"state": "completed", "split": "dev", "rows": len(rows)})
    for name, result in metrics.items():
        log(f"Mukri {name} MER {result['MER']:.6f}")


if __name__ == "__main__":
    main()
