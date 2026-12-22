"""Export the audited clean ByT5 recipe with only the Mukri specialization."""

import argparse
import time
from collections import Counter
from pathlib import Path

from scripts.audit_new_set import LANGUAGES, ROOT, TEST_FILE, count_forms, load_data
from scripts.compare_byt5_mac import MODELS, WEIGHT_HASHES
from scripts.evaluate_mukri_byt5_transfer import MUKRI
from scripts.existing_set_data import sha256
from scripts.export_new_set_adapted import generate_subset, row_keys
from scripts.mac_decode_ablation import read_json
from scripts.mac_training_ablation import model_from_adapter
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import CACHE, MODEL, LocalByT5, apply_model, prepare_examples, prepare_output
from scripts.run_new_set_joint import clean_train
from scripts.run_new_set_qwen import evaluate, package_predictions

EXPERIMENTS = ROOT / "experiments"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=int, default=10)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    if args.minutes < 1 or any(EXPERIMENTS not in path.parents for path in (run, output)) or output.exists():
        parser.error("Use a completed dev run and a new output directory under experiments")

    started = time.monotonic()
    report = read_json(run / "report.json")
    ablation = read_json(run / "adapter-ablation.json")
    dev_artifact = run / "dev-predictions.json"
    dev_hash = sha256(dev_artifact)
    if (read_json(run / "status.json") != {"state": "completed", "split": "dev"}
            or not dev_hash == report["dev_predictions_sha256"] == ablation["predictions_sha256"]
            or report["model"] != MODEL or report["revision"] != MODELS["base"]
            or not sha256(CACHE / "pytorch_model.bin") == report["base_sha256"] == WEIGHT_HASHES["base"]):
        raise ValueError("The model or dev records differ from the completed clean run")
    adapters = {"balanced": run / "balanced-adapter", MUKRI: run / MUKRI}
    adapter_hashes = {name: sha256(folder / "adapter_model.safetensors") for name, folder in adapters.items()}
    if any(report["training"][name]["adapter_sha256"] != digest for name, digest in adapter_hashes.items()):
        raise ValueError("An adapter differs from the dev run")
    dev, test, old_train, _, inputs = load_data()
    hashes = report["input_sha256"]
    if (any(str(path.relative_to(ROOT)) not in hashes for path in inputs)
            or any(sha256(ROOT / path) != digest for path, digest in hashes.items())):
        raise ValueError("The dev or training inputs changed")
    train, excluded = clean_train(old_train, dev, test)
    if excluded != read_json(run / "exclusions.json") or len(train) != report["training_sentences"]:
        raise ValueError("The train exclusions differ from the clean run")
    pairs, exact, folded, _ = prepare_examples(train, count_forms(train))
    if len(pairs) != report["training"]["balanced"]["examples"]:
        raise ValueError("The cleaned training-pair count changed")
    languages_trained = {example.lang for example in pairs}
    archived = read_json(dev_artifact)
    if archived["rows"] != row_keys(dev):
        raise ValueError("The official dev row order changed")
    fixed, pending, counts = prepare_output(dev, exact, folded, languages_trained)
    dev_predictions = archived["predictions"]
    if [" ".join(line) for line in fixed] != dev_predictions["clean_lookup"]:
        raise ValueError("The clean dictionary failed to reproduce")

    output.mkdir()
    inference = LocalByT5(output, args.minutes)
    model = model_from_adapter(inference, CACHE, adapters["balanced"])
    dev_answers = apply_model(inference, model, dev, fixed, pending, counts, "dev_balanced")
    if dev_answers != dev_predictions["clean_balanced"]:
        raise ValueError("Clean balanced dev inference failed to reproduce")

    def mukri_rows(rows):
        return [i for i, row in enumerate(rows) if row["glottocode"] == MUKRI]

    test_fixed, test_pending, test_counts = prepare_output(test, exact, folded, languages_trained)
    answers = apply_model(inference, model, test, test_fixed, test_pending, test_counts, "test_balanced")
    del model
    inference.clean()
    model = model_from_adapter(inference, CACHE, adapters[MUKRI])
    indices = mukri_rows(dev)
    changed, _ = generate_subset(inference, model, MUKRI, [dev[i] for i in indices], [dev_answers[i] for i in indices],
                                 exact, folded, "dev_mukri")
    if changed != [dev_predictions["clean_adapted"][i] for i in indices]:
        raise ValueError("Mukri dev inference failed to reproduce")
    for i, gloss in zip(indices, changed, strict=True):
        dev_answers[i] = gloss
    metrics = evaluate(dev, dev_answers)
    if metrics != ablation["metrics"]["all"]["mukri_only"]:
        raise ValueError("Official dev metrics differ from the Mukri-only ablation")
    indices = mukri_rows(test)
    changed, test_counts[MUKRI] = generate_subset(inference, model, MUKRI, [test[i] for i in indices],
                                                 [answers[i] for i in indices], exact, folded, "test_mukri")
    for i, gloss in zip(indices, changed, strict=True):
        answers[i] = gloss

    languages = Counter(row["glottocode"] for row in test)
    if set(languages) != set(LANGUAGES) or sha256(TEST_FILE) != hashes[str(TEST_FILE.relative_to(ROOT))]:
        raise ValueError("The official test template changed during inference")
    packaged = package_predictions(output, test, answers)
    save_json(output / "manifest.json", {
        "dev_run": str(run.relative_to(ROOT)), "selected": "mukri_only", "dev_metrics": metrics,
        "dev_predictions_sha256": dev_hash, "model": MODEL, "revision": report["revision"],
        "base_sha256": report["base_sha256"], "adapter_sha256": adapter_hashes, "exclusions": len(excluded),
        "exclusions_sha256": sha256(run / "exclusions.json"), "input_sha256": hashes,
        "files_sha256": packaged, "test_rows": len(test), "languages": languages, "coverage": test_counts,
        "elapsed_seconds": time.monotonic() - started, "sampled_peak_mps_gib": inference.peak_bytes / 2**30,
    })
    save_json(output / "status.json", {"state": "completed", "test_rows": len(test)})
    log(f"Verified {len(test)} rows in {output / 'new_set_submission.zip'}")


if __name__ == "__main__":
    main()
