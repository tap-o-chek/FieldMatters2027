#!/usr/bin/env python3
"""Compare Google ByT5 sizes with matched word-level LoRA runs on Apple MPS."""

import argparse
import gc
import math
import random
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from scripts.adapt_word_existing_set import expanded_words
from scripts.compare_existing_set_hybrids import word_positions
from scripts.existing_set_data import MAX_INPUT, evaluate, prepare, sha256
from scripts.refine_existing_set import project, requests
from scripts.run_existing_set import REVISION, SEED, log, save_json

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"small": REVISION, "base": "92d8c008d55cf7c254915bac165171dfe6c20c44"}
WEIGHT_HASHES = {
    "small": "5c5aaf56299d6f2d4eaadad550a40765198828ead4d74f0a15f91cbe0961931a",
    "base": "268bdbac27c1fdb14abc20774c765f3a6fc15e6c3e67f6811f0dc8183a23bbd6",
}
GITKSAN = "gitx1241"
LEARNING_RATE = 2e-4
LORA_RANK = 16
DECODE_BATCH = 32
MAX_NEW_TOKENS = 96
MPS_MEMORY_FRACTION = 0.60


def model_paths(cache, download):
    def load(size, revision):
        path = cache / f"models--google--byt5-{size}" / "snapshots" / revision
        if download:
            from huggingface_hub import snapshot_download

            log(f"Checking local weights for ByT5-{size}")
            path = Path(snapshot_download(
                f"google/byt5-{size}", revision=revision, cache_dir=cache, token=False, max_workers=2,
                allow_patterns=["pytorch_model.bin", "config.json", "generation_config.json",
                                "tokenizer_config.json", "special_tokens_map.json"],
            ))
        weights = path / "pytorch_model.bin"
        if not weights.is_file():
            raise FileNotFoundError(f"Model weights are missing in {path}. Pass --download to fetch them.")
        if sha256(weights) != WEIGHT_HASHES[size]:
            raise ValueError(f"SHA-256 mismatch for ByT5-{size}")
        log(f"Verified weights for ByT5-{size}")
        return size, path

    with ThreadPoolExecutor(max_workers=len(MODELS)) as executor:
        pending = [executor.submit(load, size, revision) for size, revision in MODELS.items()]
        return dict(task.result() for task in pending)


def sample_batches(examples, steps, batch_size, *, language_exponent=0.5):
    by_language = defaultdict(list)
    for example in examples:
        by_language[example.lang].append(example)
    languages = sorted(by_language)
    weights = [len(by_language[lang]) ** language_exponent for lang in languages]
    rng = random.Random(SEED)
    return [
        rng.choices(by_language[rng.choices(languages, weights=weights)[0]], k=batch_size)
        for _ in range(steps)
    ]


def dev_inputs(data):
    positions, originals, prompts, _, base = requests(data, data.dev)
    _, additions, _ = expanded_words(data)
    expanded = []
    unknown = []
    for i, (position, word, prompt) in enumerate(zip(positions, originals, prompts, strict=True)):
        row, _ = position
        key = (data.dev[row]["glottocode"], unicodedata.normalize("NFC", word).casefold())
        if key in additions:
            expanded.append((position, additions[key]))
        else:
            unknown.append((i, position, word, prompt))
    fixed = project(base, [pos for pos, _ in expanded], [gloss for _, gloss in expanded])
    return [row.split() for row in fixed], unknown


def gitksan_unknown_accuracy(data, unknown, answers):
    from glossing.igt import gloss_string_to_word_glosses

    counts = Counter(total=0, scorable=0, correct=0, punctuation_aligned=0)
    for (_, (i, j), _, _), answer in zip(unknown, answers, strict=True):
        row = data.dev[i]
        if row["glottocode"] != GITKSAN:
            continue
        counts["total"] += 1
        source = row["transcription"].split()
        reference = row["glosses"].split()
        gold_index = j
        punctuation_aligned = len(reference) != len(source)
        if punctuation_aligned:
            source_words = word_positions(source)
            reference_words = word_positions(reference)
            if j not in source_words or len(source_words) != len(reference_words):
                continue
            gold_index = reference_words[source_words.index(j)]
        gold = gloss_string_to_word_glosses(reference[gold_index])
        if len(gold) == 1:
            counts["scorable"] += 1
            counts["correct"] += gloss_string_to_word_glosses(answer) == gold
            counts["punctuation_aligned"] += punctuation_aligned
    return {**counts, "accuracy": counts["correct"] / counts["scorable"]}


def train(model, tokenizer, batches, torch, check):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    losses = []
    model.train()
    for step, batch in enumerate(batches, 1):
        check()
        inputs = tokenizer([item.prompt for item in batch], padding=True, return_tensors="pt").to("mps")
        targets = tokenizer(text_target=[item.target for item in batch], padding=True, return_tensors="pt").to("mps")
        labels = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**inputs, labels=labels, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        losses.append(value)
        if step == 1 or step % 25 == 0 or step == len(batches):
            log(f"Update {step}/{len(batches)}, loss={mean(losses[-25:]):.3f}")
    return losses


def decode(model, tokenizer, unknown, torch, check):
    from glossing.igt import gloss_string_to_word_glosses

    # Similar lengths in each batch limit wasted work on padding.
    order = sorted(range(len(unknown)), key=lambda i: len(unknown[i][3].encode()))
    answers = [item[2] for item in unknown]
    accepted = 0
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(order), DECODE_BATCH):
            check()
            indices = order[offset:offset + DECODE_BATCH]
            inputs = tokenizer([unknown[i][3] for i in indices], padding=True, truncation=True,
                               max_length=MAX_INPUT, return_tensors="pt").to("mps")
            token_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1).cpu()
            texts = tokenizer.batch_decode(token_ids, skip_special_tokens=True)
            for i, tokens, text in zip(indices, token_ids.tolist(), texts, strict=True):
                text = text.strip()
                if tokenizer.eos_token_id in tokens[1:] and len(text.split()) == 1 and gloss_string_to_word_glosses(text):
                    answers[i] = text
                    accepted += 1
            if offset % (8 * DECODE_BATCH) == 0:
                log(f"Dev generation {offset + len(indices)}/{len(order)}")
    return answers, accepted


def metrics(data, fixed, unknown, answers):
    report = evaluate(data, project(fixed, [item[1] for item in unknown], answers))
    report["macro_word_accuracy"] = mean(row["Word accuracy"] for row in report["languages"].values())
    report["macro_morpheme_accuracy"] = mean(row["Morpheme accuracy"] for row in report["languages"].values())
    report["gitksan_unknown"] = gitksan_unknown_accuracy(data, unknown, answers)
    return report


def main():
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import ByT5Tokenizer, T5ForConditionalGeneration

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-minutes", type=int, default=35)
    parser.add_argument("--download", action="store_true", help="Fetch the pinned public weights into experiments")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.max_minutes) < 1:
        parser.error("Training settings must be positive")
    if not torch.backends.mps.is_available():
        parser.error("Apple MPS is required")
    torch.set_num_threads(2)
    torch.mps.set_per_process_memory_fraction(MPS_MEMORY_FRACTION)

    experiments = ROOT / "experiments"
    paths = model_paths(experiments / ".byt5-cache", args.download)

    directory = experiments / f"byt5-mac-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
    directory.mkdir()
    log(f"Report directory {directory}")
    deadline = time.monotonic() + args.max_minutes * 60

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError("Local run reached its wall-clock limit")

    data = prepare(ROOT, broad_limit=1, seed=SEED)
    batches = sample_batches(data.word, args.steps, args.batch_size)
    fixed, unknown = dev_inputs(data)
    report = {
        "config": {**vars(args), "model_revisions": MODELS, "model_sha256": WEIGHT_HASHES,
                   "seed": SEED, "train_pairs": len(data.word),
                   "learning_rate": LEARNING_RATE, "lora_rank": LORA_RANK, "device": "mps", "dtype": "bfloat16",
                   "versions": {name: version(name) for name in ("torch", "peft", "transformers", "glossing")}},
        "data": data.manifest,
        "expanded_lookup": metrics(data, fixed, unknown, [item[2] for item in unknown]),
        "models": {},
    }
    save_json(directory / "report.json", report)
    tokenizer = ByT5Tokenizer.from_pretrained(paths["small"], local_files_only=True)
    for name, path in paths.items():
        check()
        torch.manual_seed(SEED)
        started = time.monotonic()
        log(f"Training ByT5-{name} on Apple MPS")
        model = T5ForConditionalGeneration.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16)
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=LORA_RANK,
                                                lora_alpha=2 * LORA_RANK, lora_dropout=0.05,
                                                target_modules=["q", "k", "v", "o"])).to("mps")
        losses = train(model, tokenizer, batches, torch, check)
        model.save_pretrained(directory / name)
        training_seconds = time.monotonic() - started
        answers, accepted = decode(model, tokenizer, unknown, torch, check)
        result = metrics(data, fixed, unknown, answers)
        result.update(training_seconds=training_seconds, total_seconds=time.monotonic() - started,
                      mean_final_loss=mean(losses[-25:]), generated=accepted, requested=len(unknown))
        report["models"][name] = result
        save_json(directory / f"{name}-dev.json", project(fixed, [item[1] for item in unknown], answers))
        save_json(directory / "report.json", report)
        log(f"ByT5-{name} macro MER {result['macro_mer']:.6f}")
        del model
        gc.collect()
        torch.mps.empty_cache()
    log("Matched comparison completed")


if __name__ == "__main__":
    main()
