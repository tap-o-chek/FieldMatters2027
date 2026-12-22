"""Compare an in-domain Sakha LoRA adapter against the frozen surprise control."""

import argparse
import runpy
from pathlib import Path

from scripts.evaluate_polygloss_new_set import MODEL_DIR, REVISION, WEIGHTS_SHA256, decode, prompt
from scripts.evaluate_shughni_polygloss_adapter import MAX_BYTES, Sentence, joint_target, training_batches
from scripts.evaluate_surprise_translation import select
from scripts.existing_set_data import Example, read_csv, sha256
from scripts.export_surprise_shughni_adapter import previous_rows
from scripts.mac_training_ablation import fit
from scripts.refit_surprise_shughni import REFERENCE
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import LocalByT5
from scripts.run_surprise_glossing import (
    EVALUATOR_FILE, LANGUAGES, ROOT, SAKHA, SURPRISE, package, queries_for, romanize, training_data, variants,
)
from scripts.mac_decode_ablation import read_json

CONTROL = ROOT / "experiments/surprise-sakha-shughni-20261210"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.exists() or ROOT / "experiments" not in directory.parents:
        parser.error("Use a new directory under experiments")

    base = MODEL_DIR / "snapshots" / REVISION
    if sha256(base / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Unexpected PolyGloss weights")
    dev_path = SURPRISE / "dev_sakha.csv"
    paths = {lang: SURPRISE / f"{lang}_test.csv" for lang in LANGUAGES}
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in (dev_path, *paths.values())}
    dev = read_csv(dev_path)
    test = {lang: read_csv(path) for lang, path in paths.items()}
    baseline_report = read_json(CONTROL / "report.json")
    if any(digest != baseline_report["official_input_sha256"].get(name) for name, digest in hashes.items()):
        raise ValueError("The official templates differ from the baseline")
    if any(row["glosses"] or row["segmentation"] for rows in test.values() for row in rows):
        raise ValueError("Expected unlabelled test templates")
    rows, audit = training_data(dev, test["sakha"])
    if audit != baseline_report["training_audit"] or len(rows) != 407:
        raise ValueError("Sakha training rows differ from the previous overlap audit")

    archive = args.reference / "surprise_submission.zip"
    ref_report = read_json(args.reference / "report.json")
    if sha256(archive) != ref_report["output_sha256"][archive.name]:
        raise ValueError("Unexpected Shughni archive")
    reference = previous_rows(archive)
    if [row["id"] for row in reference] != [row["id"] for lang in LANGUAGES for row in test[lang]]:
        raise ValueError("The archive uses a different test row order")
    frozen_sakha = previous_rows(CONTROL / "surprise_submission.zip")[:len(test["sakha"])]
    if reference[:len(frozen_sakha)] != frozen_sakha:
        raise ValueError("The reference does not contain the frozen Sakha test predictions")

    examples, train_ids = [], []
    for index, row in enumerate(rows):
        query = queries_for([{**row, "language": "Sakha"}])[0]
        sentence = Sentence(index, row["source"], query["transcription"], romanize(row["segmentation"] or ""),
                            row["glosses"])
        source = prompt(query)
        if (target := joint_target(sentence)) and max(len(source.encode()), len(target.encode())) <= MAX_BYTES:
            examples.append(Example(source, target, SAKHA))
            train_ids.append({"id": row["id"], "source": row["source"]})
    batches = training_batches(examples, epochs=4, batch_size=2)
    directory.mkdir()
    save_json(directory / "train-index.json", train_ids)
    save_json(directory / "status.json", {"phase": "training", "steps": len(batches)})
    log(f"Sakha adapter: {len(examples)} interleaved training rows, {len(batches)} updates")
    inference = LocalByT5(directory, 10, base=base)
    adapter = directory / "adapter"
    trained = fit(inference, base, adapter, batches)

    dev_queries = queries_for(dev)
    generated, _, _ = decode(directory, dev_queries, 12, 5, adapter=adapter)
    adapted = [variants(row, query, result, {}, {}, {})["polygloss"]
               for row, query, result in zip(dev, dev_queries, generated, strict=True)]
    baseline = [row["polygloss"] for row in read_json(CONTROL / "dev-predictions.json")[:len(dev)]]
    answers = {"polygloss": baseline, "adapted": adapted}
    scorer = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]
    picked, metrics, per_row = select(scorer, dev, answers)
    if metrics["polygloss"] != baseline_report["dev_metrics"]["sakha"]["polygloss"]:
        raise ValueError("The frozen baseline did not reproduce")
    save_json(directory / "dev-predictions.json", {"ids": [row["id"] for row in dev], "predictions": answers})
    report = {"input_sha256": hashes, "audit": audit, "training": {
        **trained, "rows": len(examples), "epochs": 4, "sampled_peak_mps_gib": inference.peak_bytes / 2**30,
    }, "dev_metrics": metrics, "row_mer": per_row, "selected": picked,
        "adapter_sha256": sha256(adapter / "adapter_model.safetensors"), "reference_zip_sha256": sha256(archive)}
    log(f"Sakha official dev MER: { {name: round(value['MER'], 6) for name, value in metrics.items()} }, picked {picked}")

    if picked == "adapted":
        queries = queries_for(test["sakha"])
        generated, _, _ = decode(directory, queries, 12, 5, adapter=adapter)
        sakha = [variants(row, query, output, {}, {}, {})["polygloss"]
                 for row, query, output in zip(test["sakha"], queries, generated, strict=True)]
        outputs = {"sakha": [{"prediction": answer} for answer in sakha],
                   "shughni": [{"prediction": row["glosses"]} for row in reference[len(sakha):]]}
        report["output_sha256"] = package(directory, test, outputs, dict.fromkeys(LANGUAGES, "prediction"), hashes)
        if previous_rows(directory / "surprise_submission.zip")[len(sakha):] != reference[len(sakha):]:
            raise ValueError("The Shughni predictions changed")
    save_json(directory / "report.json", report)
    save_json(directory / "status.json", {"state": "completed", "zip_exported": "output_sha256" in report})


if __name__ == "__main__":
    main()
