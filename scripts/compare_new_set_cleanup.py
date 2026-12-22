"""Repeat the submitted ByT5 recipe with only the audited train exclusions changed."""

import argparse
import time
from collections import Counter
from pathlib import Path

from scripts.audit_new_set import ROOT, count_forms, load_data
from scripts.compare_byt5_mac import LEARNING_RATE, LORA_RANK, MODELS, WEIGHT_HASHES, sample_batches
from scripts.evaluate_mukri_byt5_transfer import MUKRI, transfer_data
from scripts.evaluate_new_set_external import BASELINE, EVEN
from scripts.existing_set_data import sha256
from scripts.export_new_set_adapted import BASE_VARIANT, EVEN_RUN, EVEN_VARIANT, MUKRI_RUN, generate_subset, row_keys
from scripts.mac_decode_ablation import read_json
from scripts.mac_training_ablation import fit, model_from_adapter
from scripts.run_existing_set import SEED, log, save_json
from scripts.run_new_set_byt5 import CACHE, MODEL, LocalByT5, apply_model, prepare_examples, prepare_output
from scripts.run_new_set_joint import POLYGLOSS, SUBMITTED, clean_train
from scripts.run_new_set_qwen import evaluate

EXPERIMENTS = ROOT / "experiments"
FILTER_CONTROL = EXPERIMENTS / "new-set-joint-20261211"


def train_adapter(inference, directory, examples, settings, *, initial=None):
    batches = sample_batches(examples, settings["steps"], settings["batch_size"],
                             language_exponent=settings.get("language_exponent", 0.5))
    result = fit(inference, CACHE, directory, batches, initial_adapter=initial)
    return {**result, "examples": len(examples), "draws": Counter(item.lang for batch in batches for item in batch),
            "adapter_sha256": sha256(directory / "adapter_model.safetensors")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, default=60)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.minutes < 1 or EXPERIMENTS not in directory.parents or directory.exists():
        parser.error("Use a positive time limit and a new directory under experiments")
    started = time.monotonic()
    original = read_json(BASELINE / "dev-report.json")
    earlier_even = read_json(EVEN_RUN / "dev-report.json")["training"][EVEN_VARIANT]
    earlier_mukri = read_json(MUKRI_RUN / "report.json")
    prior_base = read_json(BASELINE / "dev-predictions.json")
    prior_submitted = read_json(SUBMITTED / "dev-predictions.json")
    settings = original["settings"]
    if (original["model"] != MODEL or original["revision"] != MODELS["base"]
            or original["base_sha256"] != WEIGHT_HASHES["base"] or original["dtype"] != "bfloat16"
            or original["device"] != "mps" or settings["lora_rank"] != LORA_RANK):
        raise ValueError("The source run differs from the original model or training recipe")
    if any(r["seed"] != SEED or r["learning_rate"] != LEARNING_RATE
           for r in (settings, earlier_even, earlier_mukri["training"])):
        raise ValueError("The historical seed or learning rate differs from the local recipe")
    if sha256(CACHE / "pytorch_model.bin") != original["base_sha256"]:
        raise ValueError("Cached ByT5-base weights differ from the pinned original")

    dev, test, unfiltered, _, inputs = load_data()
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in inputs}
    if hashes != original["input_sha256"] or len(dev) != 752 or row_keys(dev) != prior_submitted["rows"]:
        raise ValueError("The data or the reference dev order changed")
    clean, excluded = clean_train(unfiltered, dev, test)
    if excluded != read_json(FILTER_CONTROL / "exclusions.json"):
        raise ValueError("The train exclusions differ from the audited clean run")
    examples, exact, folded, _ = prepare_examples(clean, count_forms(clean))
    earlier_training_counts = original["train_examples"]
    current_training_counts = Counter(example.lang for example in examples)
    affected_languages = {row["language"] for row in excluded}
    if any(current_training_counts[lang] != count for lang, count in earlier_training_counts.items()
           if lang not in affected_languages):
        raise ValueError("Example counts outside the cleaned languages changed")
    even_pairs = [example for example in examples if example.lang == EVEN]
    mukri_pairs, transfer_source, transfer_hashes = transfer_data()
    if (len(even_pairs) != earlier_even["train_pairs"] or transfer_hashes != earlier_mukri["input_sha256"]
            or transfer_source != earlier_mukri["eligible_training_data"]):
        raise ValueError("The Even or Central Kurdish specialization training data changed")
    paired = read_json(POLYGLOSS / "dev-predictions.json")
    indices = [row["dev_index"] for row in paired]
    strict_indices = read_json(FILTER_CONTROL / "stricter-dev-comparison.json")["dev_indices"]
    if len(set(indices)) != 161 or len(set(strict_indices)) != 57 or not set(strict_indices) <= set(indices):
        raise ValueError("The paired comparison subsets changed")
    if any((row["id"], row["glottocode"]) != (dev[i]["id"], dev[i]["glottocode"])
           for i, row in zip(indices, paired, strict=True)):
        raise ValueError("The saved 161-row subset order changed")

    directory.mkdir()
    save_json(directory / "status.json", {"state": "training", "stage": "base"})
    save_json(directory / "exclusions.json", excluded)
    log(f"Matched rerun: {len(clean)} sentences, {len(excluded)} exclusions, {len(examples)} word pairs")
    inference = LocalByT5(directory, args.minutes)
    base = directory / "balanced-adapter"
    training = {"balanced": train_adapter(inference, base, examples, settings)}
    outputs, pending, stats = prepare_output(dev, exact, folded, current_training_counts)
    lookup = [" ".join(groups) for groups in outputs]
    model = model_from_adapter(inference, CACHE, base)
    clean_base = apply_model(inference, model, dev, outputs, pending, stats, "dev_balanced")
    del model
    inference.clean()
    predictions = {"old_lookup": prior_base["improved_lookup"], "clean_lookup": lookup,
                   "old_balanced": prior_base[BASE_VARIANT], "clean_balanced": clean_base,
                   "old_adapted": prior_submitted["adapted"]}
    save_json(directory / "dev-predictions.json", {"rows": row_keys(dev), "predictions": predictions})
    log(f"Clean balanced ByT5, 752-row macro MER {evaluate(dev, clean_base)['macro_mer']:.6f}")

    adapted = list(clean_base)
    adaptation_coverage = {}
    for lang, pairs, config in ((EVEN, even_pairs, earlier_even), (MUKRI, mukri_pairs, earlier_mukri["training"])):
        save_json(directory / "status.json", {"state": "training", "stage": lang})
        target = directory / lang
        selection = [i for i, row in enumerate(dev) if row["glottocode"] == lang]
        training[lang] = train_adapter(inference, target, pairs, config, initial=base)
        model = model_from_adapter(inference, CACHE, target)
        updated, adaptation_coverage[lang] = generate_subset(inference, model, lang, [dev[i] for i in selection],
                                                            [clean_base[i] for i in selection], exact, folded, f"dev_{lang}")
        for i, answer in zip(selection, updated, strict=True):
            adapted[i] = answer
        del model
        inference.clean()
    predictions["clean_adapted"] = adapted
    full = {name: evaluate(dev, answers) for name, answers in predictions.items()}
    if (full["old_balanced"] != original["metrics"][BASE_VARIANT]
            or full["old_adapted"] != read_json(SUBMITTED / "dev-report.json")["metrics"]["adapted"]):
        raise ValueError("Historical validation metrics failed to reproduce")
    comparisons = {"all": full}
    for label, subset in (("paired_161", indices), ("stricter_57", strict_indices)):
        rows = [dev[i] for i in subset]
        comparisons[label] = {name: evaluate(rows, [answers[i] for i in subset])
                              for name, answers in predictions.items()}
    save_json(directory / "dev-predictions.json", {"rows": row_keys(dev), "predictions": predictions})
    save_json(directory / "report.json", {
        "split": "dev", "model": MODEL, "revision": original["revision"], "base_sha256": original["base_sha256"],
        "training": training, "settings": settings, "training_sentences": len(clean), "excluded": len(excluded),
        "input_sha256": {**hashes, **transfer_hashes}, "metrics": comparisons, "adaptation_coverage": adaptation_coverage,
        "subsets": {"paired_161": indices, "stricter_57": strict_indices},
        "dev_predictions_sha256": sha256(directory / "dev-predictions.json"),
        "sampled_peak_mps_gib": inference.peak_bytes / 2**30, "elapsed_seconds": time.monotonic() - started,
    })
    save_json(directory / "status.json", {"state": "completed", "split": "dev"})
    for label, variants in comparisons.items():
        log(f"{label}: { {name: round(metrics['macro_mer'], 6) for name, metrics in variants.items()} }")


if __name__ == "__main__":
    main()
