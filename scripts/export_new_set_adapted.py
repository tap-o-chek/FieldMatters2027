"""Combine audited Even and Mukri ByT5 adapters and export if dev macro MER improves."""

import argparse
import csv
import io
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from scripts.audit_new_set import LANGUAGES, ROOT, TEST_FILE, count_forms, load_data
from scripts.compare_byt5_mac import MODELS, WEIGHT_HASHES
from scripts.evaluate_mukri_byt5_transfer import MUKRI, transfer_data
from scripts.evaluate_new_set_external import BASELINE, EVEN
from scripts.existing_set_data import sha256
from scripts.export_existing_set import template, validate_shape
from scripts.mac_decode_ablation import read_json
from scripts.mac_training_ablation import model_from_adapter
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import CACHE, MODEL, LocalByT5, apply_model, prepare_examples, prepare_output
from scripts.run_new_set_qwen import evaluate, package_predictions

EXPERIMENTS = ROOT / "experiments"
EVEN_RUN = EXPERIMENTS / "new-set-external-20261210"
MUKRI_RUN = EXPERIMENTS / "new-set-mukri-transfer-20261210"
BASE_EXPORT = BASELINE / "export-20261210"
BASE_VARIANT = "lookup_plus_byt5"
EVEN_VARIANT = "even_more_steps"
MUKRI_VARIANT = "after_mukri_prompt"


def row_keys(rows):
    return [{key: row[key] for key in ("id", "glottocode")} for row in rows]


def completed(path):
    if read_json(path / "status.json")["state"] != "completed":
        raise ValueError(f"Incomplete run: {path}")


def base_test_predictions(test, test_digest, initial):
    completed(BASE_EXPORT)
    report = read_json(BASE_EXPORT / "manifest.json")
    path = BASE_EXPORT / "new_set_submission.zip"
    if (sha256(path) != report["files_sha256"][path.name]
            or report["test_template"]["sha256"] != test_digest
            or report["adapter_sha256"] != initial["adapter_sha256"]
            or report["selected_policy"] != BASE_VARIANT):
        raise ValueError("The saved test ZIP does not match the balanced dev run")
    encoding, _, fields, rows = template(TEST_FILE)
    if rows != test:
        raise ValueError("The official test template changed")
    with ZipFile(path) as archive:
        if archive.namelist() != ["predictions.csv"] or archive.testzip() is not None:
            raise ValueError("The baseline ZIP is invalid")
        reader = csv.DictReader(io.TextIOWrapper(archive.open("predictions.csv"), encoding=encoding, newline=""),
                                strict=True)
        predictions = list(reader)
    validate_shape(fields, rows, reader.fieldnames, predictions)
    return [row["glosses"] for row in predictions]


def generate_subset(inference, model, language, rows, baseline, exact, folded, phase):
    _, pending, counts = prepare_output(rows, exact, folded, {language})
    groups = [line.split() for line in baseline]
    predictions = apply_model(inference, model, rows, groups, pending, counts, phase)
    counts[language]["changed_rows"] = sum(old != new for old, new in zip(baseline, predictions, strict=True))
    return predictions, counts[language]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, default=10)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.minutes < 1 or EXPERIMENTS not in directory.parents or directory.exists():
        parser.error("Use a positive time limit and a new directory under experiments")
    started = time.monotonic()
    for run in (BASELINE, EVEN_RUN, MUKRI_RUN):
        completed(run)
    initial = read_json(BASELINE / "dev-report.json")
    even = read_json(EVEN_RUN / "dev-report.json")
    mukri = read_json(MUKRI_RUN / "report.json")
    dev, test, train, _, files = load_data()
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in files}
    if hashes != initial["input_sha256"] or any(even["input_sha256"][path] != digest for path, digest in hashes.items()):
        raise ValueError("The frozen new_set inputs changed")

    baseline_path = BASELINE / "dev-predictions.json"
    even_path = EVEN_RUN / "dev-predictions.json"
    mukri_path = MUKRI_RUN / "dev-predictions.json"
    baseline_file, even_file, mukri_file = map(read_json, (baseline_path, even_path, mukri_path))
    baseline = baseline_file[BASE_VARIANT]
    if (even["baseline_predictions_sha256"] != sha256(baseline_path)
            or even["dev_predictions_sha256"] != sha256(even_path)
            or mukri["predictions_sha256"] != sha256(mukri_path)
            or even_file["rows"] != row_keys(dev)
            or even_file["predictions"]["frozen_byt5"] != baseline):
        raise ValueError("The stored dev predictions do not match the frozen data and model")

    indices = {lang: [i for i, row in enumerate(dev) if row["glottocode"] == lang] for lang in (EVEN, MUKRI)}
    if (len(dev) != 752 or [len(indices[lang]) for lang in (EVEN, MUKRI)] != [2, 2]
            or mukri_file["rows"] != [{"index": i, **row_keys([dev[i]])[0]} for i in indices[MUKRI]]
            or [baseline[i] for i in indices[MUKRI]] != mukri_file["predictions"]["copy"]):
        raise ValueError("The Even and Mukri dev subsets differ from the source runs")
    combined = list(even_file["predictions"][EVEN_VARIANT])
    if any(before != after and row["glottocode"] != EVEN
           for row, before, after in zip(dev, baseline, combined, strict=True)):
        raise ValueError("The Even route changed another language")
    for i, gloss in zip(indices[MUKRI], mukri_file["predictions"][MUKRI_VARIANT], strict=True):
        combined[i] = gloss
    metrics = {"baseline": evaluate(dev, baseline), "adapted": evaluate(dev, combined)}
    if (metrics["baseline"] != initial["metrics"][BASE_VARIANT]
            or metrics["adapted"]["languages"][EVEN] != even["metrics"][EVEN_VARIANT]["languages"][EVEN]
            or metrics["adapted"]["languages"][MUKRI]["MER"] != mukri["metrics"][MUKRI_VARIANT]["MER"]):
        raise ValueError("The official scorer did not reproduce the saved metrics")
    improved = metrics["adapted"]["macro_mer"] < metrics["baseline"]["macro_mer"]
    directory.mkdir()
    save_json(directory / "dev-report.json", {"rows": len(dev), "metrics": metrics, "improved": improved})
    save_json(directory / "dev-predictions.json", {"rows": row_keys(dev), "baseline": baseline, "adapted": combined})
    log(f"Official dev macro MER: {metrics['baseline']['macro_mer']:.6f} -> {metrics['adapted']['macro_mer']:.6f}")
    if not improved:
        save_json(directory / "status.json", {"state": "completed", "exported": False})
        return

    weight_digest = sha256(CACHE / "pytorch_model.bin")
    adapters = {EVEN: (EVEN_RUN / EVEN_VARIANT, even["training"][EVEN_VARIANT]["adapter_sha256"]),
                MUKRI: (MUKRI_RUN / "central-kurdish-adapter", mukri["trained_adapter_sha256"])}
    if (initial["model"] != MODEL or mukri["model"] != MODEL or initial["revision"] != MODELS["base"]
            or not weight_digest == WEIGHT_HASHES["base"] == initial["base_sha256"] == mukri["base_sha256"]
            or initial["adapter_sha256"] != mukri["initial_adapter_sha256"]
            or sha256(BASELINE / "adapter/adapter_model.safetensors") != initial["adapter_sha256"]
            or any(sha256(path / "adapter_model.safetensors") != digest for path, digest in adapters.values())):
        raise ValueError("Model weights differ from the audited dev runs")
    pairs, exact, folded, alignment = prepare_examples(train, count_forms(train))
    train_examples = Counter(pair.lang for pair in pairs)
    if (train_examples != initial["train_examples"] or alignment != initial["alignment"]
            or train_examples[EVEN] != even["training"][EVEN_VARIANT]["train_pairs"] or train_examples[MUKRI]):
        raise ValueError("The original dictionary or the Even training corpus changed")
    _, transfer_source, transfer_hashes = transfer_data()
    if transfer_source != mukri["eligible_training_data"] or transfer_hashes != mukri["input_sha256"]:
        raise ValueError("The Central Kurdish transfer audit differs from the source run")
    test_digest = hashes[str(TEST_FILE.relative_to(ROOT))]
    base_test = base_test_predictions(test, test_digest, initial)
    test_predictions = list(base_test)
    inference = LocalByT5(directory, args.minutes)
    coverage = {}
    for lang, (adapter, _) in adapters.items():
        model = model_from_adapter(inference, CACHE, adapter)
        selection = indices[lang]
        reproduced, _ = generate_subset(inference, model, lang, [dev[i] for i in selection],
                                        [baseline[i] for i in selection], exact, folded, f"dev_{lang}")
        if reproduced != [combined[i] for i in selection]:
            raise ValueError(f"Dev inference with the packaged policy did not reproduce {lang}")
        selection = [i for i, row in enumerate(test) if row["glottocode"] == lang]
        updated, coverage[lang] = generate_subset(inference, model, lang, [test[i] for i in selection],
                                                  [base_test[i] for i in selection], exact, folded, f"test_{lang}")
        del model
        inference.clean()
        for i, gloss in zip(selection, updated, strict=True):
            test_predictions[i] = gloss
    languages = Counter(row["glottocode"] for row in test)
    if set(languages) != set(LANGUAGES) or sha256(TEST_FILE) != test_digest:
        raise ValueError("The test template changed during generation")
    outputs = package_predictions(directory, test, test_predictions)
    save_json(directory / "manifest.json", {
        "model": MODEL, "revision": initial["revision"], "base_sha256": weight_digest,
        "policy": "Frozen lookup and word generation with LoRA selected by the language code",
        "baseline_test_zip_sha256": sha256(BASE_EXPORT / "new_set_submission.zip"),
        "baseline_adapter_sha256": initial["adapter_sha256"],
        "adapted_languages": {lang: {"path": str(path.relative_to(ROOT)), "sha256": digest}
                              for lang, (path, digest) in adapters.items()},
        "input_sha256": {**hashes, **transfer_hashes}, "files_sha256": outputs, "test_rows": len(test),
        "languages": languages, "coverage": coverage, "dev_metrics": metrics,
        "dev_predictions_sha256": sha256(directory / "dev-predictions.json"),
        "sampled_peak_mps_driver_gib": inference.peak_bytes / 2**30, "elapsed_seconds": time.monotonic() - started,
    })
    save_json(directory / "status.json", {"state": "completed", "exported": True, "test_rows": len(test)})
    log(f"Verified {len(test)} rows in {directory / 'new_set_submission.zip'}")


if __name__ == "__main__":
    main()
