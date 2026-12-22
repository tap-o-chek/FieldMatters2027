"""Compare clean sentence-level ByT5 with the existing Japhug word system."""

import argparse
import random
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import ROOT, count_forms, load_data
from scripts.compare_byt5_mac import WEIGHT_HASHES
from scripts.compare_existing_set_hybrids import accent_key
from scripts.evaluate_shughni_polygloss_adapter import training_batches
from scripts.existing_set_data import Example, read_csv, sha256, text_key
from scripts.mac_decode_ablation import read_json
from scripts.mac_training_ablation import fit, model_from_adapter
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import CACHE, LocalByT5, prepare_examples
from scripts.run_new_set_joint import clean_train
from scripts.run_new_set_qwen import evaluate, form_key, package_predictions

JAPHUG = "japh1234"
BASELINE = ROOT / "experiments/new-set-matched-clean-20261211"
EXPORT = BASELINE / "export-mukri-20261211"
MAX_BYTES = 448


def sentence_prompt(row):
    return f"gloss sentence {JAPHUG}: {row['transcription']}\ntranslation: {row['translation'] or ''}"


def hint_prompt(row, counts, *, held_out=None, rng=None):
    words = row["transcription"].split()
    local = defaultdict(Counter)
    if held_out is not None:
        for word, gloss in zip(words, held_out, strict=True):
            local[form_key(word)][gloss] += 1
    hints = []
    for word in words:
        key = form_key(word)
        choices = counts.get(key, Counter()) - local[key]
        gloss = "?"
        if choices and (rng is None or rng.random() >= .2):
            best = min(choices, key=lambda name: (-choices[name], name))
            if choices[best] >= 2 and choices[best] >= .7 * choices.total():
                gloss = best
        hints.append(gloss)
    return sentence_prompt(row) + "\nKnown glosses: " + " ".join(hints)


def generate(inference, model, rows, name, *, make_prompt=sentence_prompt):
    prompts = [make_prompt(row) for row in rows]
    answers = [None] * len(rows)
    torch, tokenizer = inference.torch, inference.tokenizer
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i].encode()))
    with torch.inference_mode():
        for start in range(0, len(order), 12):
            inference.guard()
            indices = order[start:start + 12]
            inputs = tokenizer([prompts[i] for i in indices], padding=True, return_tensors="pt").to("mps")
            output = model.generate(**inputs, max_new_tokens=384, num_beams=2, do_sample=False).cpu()
            for i, ids, decoded in zip(indices, output.tolist(), tokenizer.batch_decode(output, skip_special_tokens=True), strict=True):
                parsed = gloss_string_to_word_glosses(decoded)
                if tokenizer.eos_token_id in ids[1:] and parsed:
                    answers[i] = parsed
            if start % 120 == 0 or start + len(indices) == len(order):
                log(f"Japhug {name}: {start + len(indices)}/{len(order)}")
    return answers


def variants(rows, frozen, generations, exact, folded):
    direct, hybrid = [], []
    for row, baseline, glosses in zip(rows, frozen, generations, strict=True):
        tokens = row["transcription"].split()
        count = [i for i, word in enumerate(tokens) if text_key(word)]
        old = baseline.split()
        if len(tokens) != len(old):
            raise ValueError(f"Existing groups do not align for {row['id']}")
        if glosses is None or len(glosses) != len(count):
            direct.append(baseline)
            hybrid.append(baseline)
            continue
        all_predicted = old.copy()
        for position, answer in zip(count, glosses, strict=True):
            all_predicted[position] = answer
            if form_key(tokens[position]) not in exact and accent_key(tokens[position]) not in folded:
                old[position] = answer
        direct.append(" ".join(all_predicted))
        hybrid.append(" ".join(old))
    return {"sentence": direct, "lookup_plus_sentence": hybrid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--hints-from", type=Path)
    parser.add_argument("--test-reference", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if ROOT / "experiments" not in directory.parents or directory.exists() != args.resume:
        parser.error("Use a new directory under experiments or pass --resume for a trained run")
    dev, test, train, _, files = load_data()
    manifest = read_json(EXPORT / "manifest.json")
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in files}
    if any(manifest["input_sha256"].get(name) != digest for name, digest in hashes.items()):
        raise ValueError("Input data differ from the cleaned submission")
    train, exclusions = clean_train(train, dev, test)
    if exclusions != read_json(BASELINE / "exclusions.json"):
        raise ValueError("Clean train exclusions did not reproduce")
    if sha256(CACHE / "pytorch_model.bin") != WEIGHT_HASHES["base"]:
        raise ValueError("Unexpected ByT5-base weights")
    counts = count_forms(train)
    _, exact, folded, _ = prepare_examples(train, counts)
    mode = "with_dictionary_hints" if args.hints_from else "sentence"
    make_prompt = partial(hint_prompt, counts=counts[JAPHUG]) if args.hints_from else sentence_prompt
    initial = None
    if args.hints_from:
        initial = args.hints_from / "adapter"
        initial_report = read_json(args.hints_from / "report.json")
        if sha256(initial / "adapter_model.safetensors") != initial_report["adapter_sha256"]:
            raise ValueError("The initial adapter does not match the strict sentence run")
    rng = random.Random(2027)
    rows = [row for row in train.values() if row["glottocode"] == JAPHUG]
    examples, training_ids = [], []
    for row in rows:
        groups = gloss_string_to_word_glosses(row["glosses"])
        if args.hints_from and len(groups) != len(row["transcription"].split()):
            continue
        source = make_prompt(row, held_out=groups, rng=rng) if args.hints_from else make_prompt(row)
        answer = " ".join(groups)
        if answer and max(len(source.encode()), len(answer.encode())) <= MAX_BYTES:
            examples.append(Example(source, answer, JAPHUG))
            training_ids.append([row["source"], row["id"]])
    original = read_json(BASELINE / "dev-predictions.json")
    if original["rows"] != [{k: row[k] for k in ("id", "glottocode")} for row in dev]:
        raise ValueError("Dev row order changed")
    control = original["predictions"]["clean_balanced"]
    selection = [i for i, row in enumerate(dev) if row["glottocode"] == JAPHUG]
    if args.hints_from:
        known_control = read_json(ROOT / "experiments/polygloss-new-set-20261209/dev-predictions.json")
        indices = {row["dev_index"] for row in known_control}
        selection = [i for i in selection if i in indices]
    strict = read_json(BASELINE / "report.json")["subsets"]["stricter_57"]
    strict_positions = [i for i, j in enumerate(selection) if j in strict]
    all_dev = [dev[i] for i in selection]
    all_old = [control[i] for i in selection]

    directory.mkdir(exist_ok=args.resume)
    if args.resume:
        if read_json(directory / "training-ids.json") != training_ids or not (directory / "adapter/training.json").is_file():
            raise ValueError("Cannot resume from a different training set or an incomplete adapter")
    else:
        save_json(directory / "training-ids.json", training_ids)
    epochs = 1 if args.hints_from else 2
    batches = training_batches(examples, epochs=epochs, batch_size=4)
    save_json(directory / "status.json", {"phase": "training", "steps": len(batches)})
    log(f"Japhug: {len(examples)} cleaned sentences, {len(batches)} updates")
    inference = LocalByT5(directory, 30)
    adapter = directory / "adapter"
    training = fit(inference, CACHE, adapter, batches, initial_adapter=initial)
    model = model_from_adapter(inference, CACHE, adapter)
    decoded = generate(inference, model, all_dev, "dev", make_prompt=make_prompt)
    predictions = {"baseline": all_old, **variants(all_dev, all_old, decoded, exact[JAPHUG], folded[JAPHUG])}
    full = {k: evaluate(all_dev, answers, languages=(JAPHUG,)) for k, answers in predictions.items()}
    subset = {k: evaluate([all_dev[i] for i in strict_positions], [answers[i] for i in strict_positions], languages=(JAPHUG,))
              for k, answers in predictions.items()}
    picked = min((name for name in full if name != "baseline"
                  and full[name]["macro_mer"] < full["baseline"]["macro_mer"]
                  and subset[name]["macro_mer"] < subset["baseline"]["macro_mer"]),
                 key=lambda name: subset[name]["macro_mer"], default=None)
    log(f"Japhug MER full { {k: round(v['macro_mer'], 6) for k,v in full.items()} }, cleanest { {k: round(v['macro_mer'], 6) for k,v in subset.items()} }")
    save_json(directory / "dev-predictions.json", {"ids": [r["id"] for r in all_dev], "predictions": predictions})
    report = {"input_sha256": hashes, "training": {**training, "rows": len(examples), "epochs": epochs, "mode": mode},
              "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
              "full": full, "stricter": subset, "strict_dev_ids": [all_dev[i]["id"] for i in strict_positions],
              "dev_predictions_sha256": sha256(directory / "dev-predictions.json"), "selected": picked}
    if picked is not None:
        ref = args.test_reference if args.test_reference else EXPORT
        path = ref / "predictions.csv"
        expected = read_json(ref / "report.json")["package"][path.name] if args.test_reference else manifest["files_sha256"][path.name]
        if sha256(path) != expected:
            raise ValueError("Previous test predictions differ from the manifest")
        old = read_csv(path)
        if [row["id"] for row in old] != [row["id"] for row in test]:
            raise ValueError("Unexpected test row order")
        test_indices = [i for i,row in enumerate(test) if row["glottocode"] == JAPHUG]
        targets = [test[i] for i in test_indices]
        original_answers = [row["glosses"] for row in old]
        generated = generate(inference, model, targets, "test", make_prompt=make_prompt)
        updated = variants(targets, [original_answers[i] for i in test_indices], generated,
                           exact[JAPHUG], folded[JAPHUG])[picked]
        for i, answer in zip(test_indices, updated, strict=True):
            original_answers[i] = answer
        report["package"] = package_predictions(directory, test, original_answers)
    save_json(directory / "report.json", report)
    save_json(directory / "status.json", {"state": "completed", "zip_exported": picked is not None})


if __name__ == "__main__":
    main()
