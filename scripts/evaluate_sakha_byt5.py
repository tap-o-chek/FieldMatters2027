"""Fine-tune ByT5-base on the approved Sakha sentences and compare on official dev."""

import argparse
import random
import runpy
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import EVALUATOR_FILE, ROOT
from scripts.compare_byt5_mac import LEARNING_RATE, LORA_RANK, MODELS, WEIGHT_HASHES
from scripts.existing_set_data import Example, eligible, read_csv, sha256
from scripts.mac_decode_ablation import read_json
from scripts.mac_training_ablation import fit, model_from_adapter
from scripts.run_existing_set import SEED, log, save_json
from scripts.run_new_set_byt5 import CACHE, MODEL, LocalByT5
from scripts.run_surprise_glossing import ALIASES, SAKHA, SURPRISE, romanize, training_data

POLYGLOSS_RUN = ROOT / "experiments/surprise-sakha-shughni-20261210"
MAX_NEW_TOKENS = 256
BEAMS = 2


def prompt(row):
    source = " ".join(romanize(row["transcription"]).translate(ALIASES).split())
    text = f"gloss {SAKHA}: {source}"
    if translation := " ".join((row.get("translation") or "").split()):
        metalanguage = row["metalanguage"] or "unknown"
        text += f"\ntranslation ({metalanguage}): {translation}"
    return text


def batches_for(examples, epochs, batch_size):
    rng = random.Random(SEED)
    batches = []
    for _ in range(epochs):
        shuffled = list(examples)
        rng.shuffle(shuffled)
        batches.extend(shuffled[i:i + batch_size] for i in range(0, len(shuffled), batch_size))
    return batches


def decode(inference, model, rows):
    queries = [prompt(row) for row in rows]
    answers = [" ".join(row["transcription"].split()) for row in rows]
    generations = [None] * len(rows)
    tokenizer = inference.tokenizer
    with inference.torch.inference_mode():
        for batch in inference.batches("sakha_dev", queries, 4):
            encoded = inference.encode([queries[i] for i in batch])
            output = model.generate(**encoded, max_new_tokens=MAX_NEW_TOKENS, num_beams=BEAMS, do_sample=False).cpu()
            for i, ids, text in zip(batch, output.tolist(),
                                    tokenizer.batch_decode(output, skip_special_tokens=True), strict=True):
                text = " ".join(text.split())
                accepted = tokenizer.eos_token_id in ids[1:] and bool(gloss_string_to_word_glosses(text))
                generations[i] = {"text": text, "accepted": accepted}
                if accepted:
                    answers[i] = text
    return answers, generations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--minutes", type=int, default=12)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if min(args.epochs, args.batch_size, args.minutes) < 1 or ROOT / "experiments" not in directory.parents:
        parser.error("Use positive limits and write to a new directory under experiments")
    if directory.exists():
        parser.error("The experiment directory already exists")

    started = time.monotonic()
    dev_path, test_path = SURPRISE / "dev_sakha.csv", SURPRISE / "sakha_test.csv"
    previous = read_json(POLYGLOSS_RUN / "report.json")
    input_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in (dev_path, test_path, EVALUATOR_FILE)}
    if any(previous["official_input_sha256"].get(path) != digest for path, digest in input_hashes.items()
           if path != str(EVALUATOR_FILE.relative_to(ROOT))):
        raise ValueError("The Sakha development or test template changed")
    dev, test = read_csv(dev_path), read_csv(test_path)
    if len(dev) != 2 or len(test) != 44 or any(row["glosses"] or row["segmentation"] for row in test):
        raise ValueError("Expected the two official Sakha dev examples and 44 unlabelled test rows")
    rows, audit = training_data(dev, test)
    if len(rows) != 407 or audit != previous["training_audit"]:
        raise ValueError("Sakha data differ from the original 407-sentence audit")

    examples = [Example(prompt(row), " ".join(row["glosses"].split()), SAKHA) for row in rows]
    if any(not eligible(example.prompt, example.target) or not gloss_string_to_word_glosses(example.target)
           for example in examples):
        raise ValueError("A training example exceeds the byte limits or has an unscorable gloss")
    batches = batches_for(examples, args.epochs, args.batch_size)
    archive = POLYGLOSS_RUN / "dev-predictions.json"
    controls = read_json(archive)[:len(dev)]
    predictions = {name: [row[name] for row in controls] for name in ("polygloss", "lookup_and_morphology")}
    scorer = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]
    gold = [row["glosses"] for row in dev]
    metrics = {name: scorer(answers, gold) for name, answers in predictions.items()}
    if any(value != previous["dev_metrics"]["sakha"][name] for name, value in metrics.items()):
        raise ValueError("Saved PolyGloss and dictionary controls did not reproduce on the official dev")
    weights = sha256(CACHE / "pytorch_model.bin")
    if weights != WEIGHT_HASHES["base"]:
        raise ValueError("Cached ByT5-base weights do not match the pinned checkpoint")

    directory.mkdir()
    save_json(directory / "train-index.json", [{"source": row["source"], "id": row["id"]} for row in rows])
    log(f"Sakha: {len(examples)} audited training sentences; {args.epochs} epochs, {len(batches)} updates")
    inference = LocalByT5(directory, args.minutes)
    adapter = directory / "adapter"
    training = fit(inference, CACHE, adapter, batches)
    model = model_from_adapter(inference, CACHE, adapter)
    predictions["byt5_sakha"], generated = decode(inference, model, dev)
    metrics["byt5_sakha"] = scorer(predictions["byt5_sakha"], gold)
    per_row = [{name: scorer([answers[i]], [gloss]) for name, answers in predictions.items()}
               for i, gloss in enumerate(gold)]
    save_json(directory / "dev-predictions.json",
              [{"id": row["id"], "glottocode": row["glottocode"],
                "predictions": {name: answers[i] for name, answers in predictions.items()},
                "byt5_generation": generated[i]} for i, row in enumerate(dev)])
    save_json(directory / "report.json", {
        "model": MODEL, "revision": MODELS["base"], "weights_sha256": weights,
        "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "polygloss_comparison": {"model": previous["model"], "revision": previous["revision"],
                                "dev_predictions_sha256": sha256(archive)},
        "device": "mps", "dtype": "bfloat16",
        "versions": {name: version(name) for name in ("torch", "transformers", "peft", "glossing")},
        "input_sha256": input_hashes, "training_audit": audit, "training_sources": Counter(row["source"] for row in rows),
        "training": {**training, "epochs": args.epochs, "examples_seen": sum(map(len, batches)),
                     "learning_rate": LEARNING_RATE, "lora_rank": LORA_RANK},
        "generation": {"beams": BEAMS, "max_new_tokens": MAX_NEW_TOKENS},
        "metrics": metrics, "row_metrics": {row["id"]: score for row, score in zip(dev, per_row, strict=True)},
        "predictions_sha256": sha256(directory / "dev-predictions.json"),
        "sampled_peak_mps_gib": inference.peak_bytes / 2**30, "elapsed_seconds": time.monotonic() - started,
    })
    save_json(directory / "status.json", {"state": "completed", "split": "dev", "rows": len(dev)})
    log(f"Sakha dev MER: PolyGloss {metrics['polygloss']['MER']:.6f}, ByT5 {metrics['byt5_sakha']['MER']:.6f}")


if __name__ == "__main__":
    main()
