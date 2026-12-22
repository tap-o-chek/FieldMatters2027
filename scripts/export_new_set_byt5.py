"""Package new_set test predictions from an audited, completed ByT5 dev run."""

import argparse
import time
from collections import Counter
from pathlib import Path

from scripts.audit_new_set import LANGUAGES, ROOT, TEST_FILE, count_forms, load_data
from scripts.compare_byt5_mac import MODELS, WEIGHT_HASHES
from scripts.existing_set_data import sha256
from scripts.mac_decode_ablation import read_json
from scripts.mac_training_ablation import model_from_adapter
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import CACHE, MODEL, LocalByT5, apply_model, prepare_examples, prepare_output
from scripts.run_new_set_qwen import package_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_run", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, default=10)
    args = parser.parse_args()
    dev_run, output = args.dev_run.resolve(), args.directory.resolve()
    experiments = ROOT / "experiments"
    if (args.minutes < 1 or output == experiments
            or not all(path.is_relative_to(experiments) for path in (dev_run, output))):
        parser.error("Use a completed run and a new output directory under experiments")
    if output.exists():
        parser.error("The output directory already exists")

    started = time.monotonic()
    report = read_json(dev_run / "dev-report.json")
    status = read_json(dev_run / "status.json")
    variant = "lookup_plus_byt5"
    if (status["state"] != "completed" or status["selected"] != variant or report["selected"] != variant
            or report["model"] != MODEL or report["revision"] != MODELS["base"]):
        raise ValueError("Expected a completed ByT5-base run with the ByT5 hybrid selected on dev")

    adapter = dev_run / "adapter"
    adapter_digest = sha256(adapter / "adapter_model.safetensors")
    weight_digest = sha256(CACHE / "pytorch_model.bin")
    if adapter_digest != report["adapter_sha256"] or weight_digest != report["base_sha256"]:
        raise ValueError("The model weights differ from the dev run")
    if weight_digest != WEIGHT_HASHES["base"]:
        raise ValueError("The base model weights differ from the pinned revision")

    dev, test, training, _, files = load_data()
    input_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in files}
    if input_hashes != report["input_sha256"]:
        raise ValueError("The input files differ from the dev run")
    pairs, exact, folded, alignment = prepare_examples(training, count_forms(training))
    train_examples = Counter(example.lang for example in pairs)
    if train_examples != report["train_examples"] or alignment != report["alignment"]:
        raise ValueError("Training pairs or dictionary alignment differ from the dev run")
    dev_outputs, _, _ = prepare_output(dev, exact, folded, train_examples)
    if [" ".join(groups) for groups in dev_outputs] != read_json(dev_run / "dev-predictions.json")["improved_lookup"]:
        raise ValueError("The dictionary differs from the saved dev predictions")

    languages = Counter(row["glottocode"] for row in test)
    if set(languages) != set(LANGUAGES):
        raise ValueError("The test CSV must cover all five languages")
    output.mkdir()
    test_digest = input_hashes[str(TEST_FILE.relative_to(ROOT))]
    groups, pending, counts = prepare_output(test, exact, folded, train_examples)
    inference = LocalByT5(output, args.minutes)
    model = model_from_adapter(inference, CACHE, adapter)
    predictions = apply_model(inference, model, test, groups, pending, counts, "test_word_glosses")
    if sha256(TEST_FILE) != test_digest:
        raise ValueError("The test template changed during prediction")
    hashes = package_predictions(output, test, predictions)
    save_json(output / "manifest.json", {"dev_run": str(dev_run.relative_to(ROOT)), "selected_policy": variant,
                                        "dev_macro_mer": report["metrics"][variant]["macro_mer"],
                                        "model": MODEL, "revision": report["revision"],
                                        "base_sha256": weight_digest, "adapter_sha256": adapter_digest,
                                        "settings": report["settings"], "test_rows": len(test), "languages": languages,
                                        "test_template": {"path": str(TEST_FILE.relative_to(ROOT)), "sha256": test_digest},
                                        "input_sha256": input_hashes, "files_sha256": hashes, "coverage": counts,
                                        "sampled_peak_mps_driver_gib": inference.peak_bytes / 2**30,
                                        "elapsed_seconds": time.monotonic() - started})
    save_json(output / "status.json", {"state": "completed", "test_rows": len(test)})
    log(f"Verified {len(test)} rows in {output / 'new_set_submission.zip'}")


if __name__ == "__main__":
    main()
