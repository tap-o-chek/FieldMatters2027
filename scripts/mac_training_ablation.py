"""Train and evaluate matched, resource-bounded ByT5 variants on the Mac."""

import argparse
import hashlib
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from scripts.compare_byt5_mac import (
    LORA_RANK, ROOT, decode, dev_inputs, gitksan_unknown_accuracy, metrics, model_paths, sample_batches, train,
)
from scripts.existing_set_data import Example, eligible, prepare, text_key, word_prompt
from scripts.mac_decode_ablation import MacInference, SMALL, candidate_recall, form_key, read_json, segment_examples
from scripts.run_existing_set import SEED, log, save_json

STEPS = 300
TRAIN_BATCH = 8


def all_inputs(data):
    fixed, words = [], []
    for i, row in enumerate(data.dev):
        source = row["transcription"].split()
        fixed.append(source)
        for j, word in enumerate(source):
            words.append((len(words), (i, j), word, word_prompt(row, " ".join(source[:j]), word, " ".join(source[j + 1:]))))
    return fixed, words


def fit(inference, base, folder, batches, *, initial_adapter=None):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    if (folder / "training.json").is_file():
        return read_json(folder / "training.json")
    inference.guard()
    torch = inference.torch
    torch.manual_seed(SEED)
    started = time.monotonic()
    model = inference.model_class.from_pretrained(base, local_files_only=True, dtype=torch.bfloat16)
    if initial_adapter is not None:
        model = PeftModel.from_pretrained(model, initial_adapter, is_trainable=True)
    else:
        config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=LORA_RANK, lora_alpha=2 * LORA_RANK,
                            lora_dropout=0.05, target_modules=["q", "k", "v", "o"])
        model = get_peft_model(model, config)
    model = model.to("mps")
    log(f"Training {folder.name}")
    losses = train(model, inference.tokenizer, batches, torch, inference.guard)
    model.save_pretrained(folder)
    result = {"steps": len(batches), "batch_size": len(batches[0]), "seed": SEED, "last_loss": losses[-1],
              "seconds": time.monotonic() - started}
    save_json(folder / "training.json", result)
    del model
    inference.clean()
    return result


def model_from_adapter(inference, base, folder):
    from peft import PeftModel

    inference.guard()
    model = inference.model_class.from_pretrained(base, local_files_only=True, dtype=inference.torch.bfloat16)
    return PeftModel.from_pretrained(model, folder).eval().to("mps")


def direct_metrics(data, fixed, words, answers):
    report = metrics(data, fixed, words, answers)
    _, unknown = dev_inputs(data)
    by_position = {word[1]: answer for word, answer in zip(words, answers, strict=True)}
    guesses = [by_position[word[1]] for word in unknown]
    report["gitksan_unknown"] = gitksan_unknown_accuracy(data, unknown, guesses)
    report["oov_exact"] = candidate_recall(data, unknown, [[answer] for answer in guesses])
    return report


def evaluate_adapter(inference, data, base, folder, fixed, words, *, direct=False, return_answers=False):
    model = model_from_adapter(inference, base, folder)
    answers, accepted = decode(model, inference.tokenizer, words, inference.torch, inference.guard)
    del model
    inference.clean()
    score = direct_metrics if direct else metrics
    result = score(data, fixed, words, answers)
    result["decoded"] = accepted
    if return_answers:
        return result, answers
    return result


def scaling(inference, data, directory, local):
    paths = model_paths(ROOT / "experiments/.byt5-cache", download=False)
    fixed, unknown = dev_inputs(data)
    batches = sample_batches(data.word, STEPS, TRAIN_BATCH)
    result = {"device": "mps"}
    for size, path in paths.items():
        adapter = local if size == "small" else directory / "base"
        training = fit(inference, path, adapter, batches)
        result[size] = evaluate_adapter(inference, data, path, adapter, fixed, unknown)
        result[size]["training"] = training
        log(f"E4 {size} MER {result[size]['macro_mer']:.6f}")
    return result


def multitask(inference, data, directory, local):
    aligned = {}
    for lang, prompt, gloss, segments, glosses in segment_examples(data):
        new_prompt = prompt.replace("gloss word", "segment and gloss word", 1)
        if any("(" in text or ")" in text for text in (*segments, *glosses)):
            continue
        separators = [*re.findall("[-=]", gloss), ""]
        output = "".join(f"{segment}({label}){separator}"
                         for segment, label, separator in zip(segments, glosses, separators, strict=True))
        if eligible(new_prompt, output) and len(output.encode()) < 96:
            aligned[lang, prompt, gloss] = Example(new_prompt, output, lang)
    batches = sample_batches(data.word, STEPS, TRAIN_BATCH)
    randomizer = random.Random(SEED)
    mixed = []
    changed = 0
    for batch in batches:
        items = []
        for example in batch:
            alternate = aligned.get((example.lang, example.prompt, example.target))
            chosen = alternate if alternate and randomizer.random() < 0.5 else example
            changed += chosen is not example
            items.append(chosen)
        mixed.append(items)
    if not changed:
        raise ValueError("No joint segment/gloss targets in the matched schedule")
    fixed, unknown = dev_inputs(data)
    baseline = evaluate_adapter(inference, data, SMALL, local, fixed, unknown)
    adapter = directory / "joint"
    training = fit(inference, SMALL, adapter, mixed)
    combined, fallback = evaluate_adapter(inference, data, SMALL, adapter, fixed, unknown, return_answers=True)
    model = model_from_adapter(inference, SMALL, adapter)
    prompts = [word[3].replace("gloss word", "segment and gloss word", 1) for word in unknown]
    drafts = inference.generate(model, prompts, "joint_decode")
    del model
    inference.clean()
    joint = []
    for draft, (_, _, word, _), backup in zip(drafts, unknown, fallback, strict=True):
        parts = re.findall(r"([^()]+)\(([^()]+)\)([-=]|$)", draft or "")
        if (parts and "".join(f"{segment}({label}){sep}" for segment, label, sep in parts) == draft
                and text_key("".join(segment for segment, _, _ in parts)) == text_key(word)):
            joint.append("".join(label + sep for _, label, sep in parts))
        else:
            joint.append(backup)
    return {"gloss_only": baseline, "joint_training_gloss_only_decode": combined,
            "joint_decode_with_gloss_fallback": metrics(data, fixed, unknown, joint),
            "joint_changed_predictions": sum(a != b for a, b in zip(joint, fallback, strict=True)), "training": training,
            "available_joint_labels": len(aligned), "joint_training_draws": changed, "total_training_draws": STEPS * TRAIN_BATCH}


def pseudo_partitions(data):
    def held_out(example):
        sentence = example.prompt.partition("\ntranslation:")[0].split(": ", 1)[1]
        key = f"{example.lang}:{text_key(sentence)}"
        return hashlib.sha256(key.encode()).digest()[0] < 39

    gold = [ex for ex in data.word if not held_out(ex)]
    masked = [ex for ex in data.word if held_out(ex)]
    random.Random(SEED).shuffle(masked)
    return gold, masked


def pseudo_data(directory, masked, guesses, audit):
    audit_rows = [{"language": ex.lang, "prompt": ex.prompt, "reference": ex.target, "pseudo": guess}
                  for ex, guess in audit]
    save_json(directory / "label-audit.json", audit_rows)
    pseudo = [replace(ex, target=guess) for ex, guess in zip(masked, guesses, strict=True) if guess]
    if not pseudo:
        raise ValueError("Teacher supplied no usable pseudolabels")
    return pseudo, {"source": "whole sentences held out from the supervised train subset",
                    "masked_size": len(masked), "pseudo_used": len(pseudo), "label_audit_size": len(audit_rows),
                    "label_audit_labelled": sum(bool(row["pseudo"]) for row in audit_rows),
                    "label_audit_exact": sum(row["pseudo"] == row["reference"] for row in audit_rows)}


def fit_pseudo(inference, data, directory, gold_batches, pseudo, result):
    by_language = defaultdict(list)
    for example in pseudo:
        by_language[example.lang].append(example)
    replacements = Counter()
    rng = random.Random(SEED)
    mixed_batches = []
    for batch in gold_batches:
        mixed = []
        for example in batch:
            alternatives = by_language[example.lang]
            if alternatives and rng.random() < 0.15:
                mixed.append(rng.choice(alternatives))
                replacements[example.lang] += 1
            else:
                mixed.append(example)
        mixed_batches.append(mixed)
    result["pseudo_training_draws"] = replacements
    student = directory / "gold-pseudo"
    result["training"] = fit(inference, SMALL, student, mixed_batches)
    fixed, words = all_inputs(data)
    result["gold_plus_pseudo"] = evaluate_adapter(inference, data, SMALL, student, fixed, words, direct=True)
    return result


def pseudo_labels(inference, data, directory, local):
    gold, masked = pseudo_partitions(data)
    masked = masked[:600]
    observer = directory / "gold"
    gold_batches = sample_batches(gold, STEPS, TRAIN_BATCH)
    fit(inference, SMALL, observer, gold_batches)
    teacher = model_from_adapter(inference, SMALL, observer)
    guesses = inference.generate(teacher, [ex.prompt for ex in masked], "pseudo_label")
    del teacher
    inference.clean()
    audit = zip(masked[:100], guesses[:100], strict=True)
    pseudo, result = pseudo_data(directory, masked[100:], guesses[100:], audit)
    fixed, words = all_inputs(data)
    result["gold_size"] = len(gold)
    result["gold"] = evaluate_adapter(inference, data, SMALL, observer, fixed, words, direct=True)
    return fit_pseudo(inference, data, directory, gold_batches, pseudo, result)


def dictionary_pseudo(inference, data, directory, local):
    def form(example):
        return example.lang, form_key(example.prompt.partition(" <")[2].partition("> ")[0])

    gold, masked = pseudo_partitions(data)
    counts = defaultdict(Counter)
    for example in gold:
        counts[form(example)][example.target] += 1
    dictionary = {key: next(iter(labels)) for key, labels in counts.items()
                  if key[1] and len(labels) == 1 and labels.total() >= 2}
    extra = masked[600:1100]
    audit = ((example, dictionary.get(form(example))) for example in masked[:100])
    pseudo, result = pseudo_data(directory, extra, [dictionary.get(form(example)) for example in extra], audit)
    result["teacher"] = "unambiguous forms seen at least twice in the supervised split"
    result["gold_size"] = len(gold)
    result["gold"] = read_json(directory.parent / "e8/report.json")["gold"]
    return fit_pseudo(inference, data, directory, sample_batches(gold, STEPS, TRAIN_BATCH), pseudo, result)


def main():
    runs = {"e4": scaling, "e6": multitask, "e8": pseudo_labels, "e8-checked": dictionary_pseudo}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=runs)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--local-adapter", type=Path, required=True)
    parser.add_argument("--max-minutes", type=int, default=60)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    inference = MacInference(args.directory, args.max_minutes)
    data = prepare(ROOT, broad_limit=1, seed=SEED)
    result = runs[args.experiment](inference, data, args.directory, args.local_adapter)
    save_json(args.directory / "report.json", result)
    log(f"{args.experiment} finished: {args.directory / 'report.json'}")


if __name__ == "__main__":
    main()
