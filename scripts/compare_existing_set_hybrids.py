#!/usr/bin/env python3
"""Compare train-only lookup and a sentence-model backoff on official dev."""

import argparse
import fcntl
import gc
import json
import os
import signal
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from scripts.existing_set_data import Example, eligible, evaluate, known, lookup, prepare, sentence_prompt, word_prompt
from scripts.run_existing_set import (
    ROOT, SEED, Run, SafeStop, Trainer, check_resources, offline_model, save_json, stop_requested, utc_now,
)


def word_positions(words):
    return [i for i, word in enumerate(words)
            if any(not unicodedata.category(char).startswith("P") for char in word)]


def accent_key(word):
    letters = unicodedata.normalize("NFD", word.casefold())
    return "".join(char for char in letters if not unicodedata.category(char).startswith("M"))


def accent_lexicon(lexicon):
    groups = defaultdict(set)
    for word, gloss in lexicon.items():
        groups[accent_key(word)].add(gloss)
    return {key: next(iter(options)) for key, options in groups.items() if key and len(options) == 1}


def combine(data, answers):
    accents = {lang: accent_lexicon(lexicon) for lang, lexicon in data.lexicon.items()}
    predictions = {name: [] for name in ("lookup_diacritics", "lookup_sentence", "lookup_diacritics_sentence")}
    changes = {"aligned_rows": 0, "sentence_backoffs": 0, "diacritics_backoffs": 0}
    for i, row in enumerate(data.dev):
        tokens = row["transcription"].split()
        groups = answers.get(i, "").split()
        source_positions, group_positions = word_positions(tokens), word_positions(groups)
        projection = {}
        if groups and len(source_positions) == len(group_positions):
            projection = {src: groups[dst] for src, dst in zip(source_positions, group_positions, strict=True)}
            changes["aligned_rows"] += 1
        lexicon = data.lexicon[row["glottocode"]]
        folded = accents[row["glottocode"]]
        accent_row, model_row, mixed_row = [], [], []
        for j, token in enumerate(tokens):
            exact = known(lexicon, token)
            accent = folded.get(accent_key(token)) if exact is None else None
            predicted = projection.get(j) if exact is None else None
            changes["sentence_backoffs"] += predicted is not None
            changes["diacritics_backoffs"] += accent is not None
            accent_row.append(exact or accent or token)
            model_row.append(exact or predicted or token)
            mixed_row.append(exact or accent or predicted or token)
        for key, words in zip(predictions, (accent_row, model_row, mixed_row), strict=True):
            predictions[key].append(" ".join(words))
    return predictions, changes


def contextual_examples(sentences):
    words = []
    for example in sentences:
        text, _, translation = example.prompt.removeprefix(f"gloss {example.lang}: ").partition("\ntranslation: ")
        source, labels = text.split(), example.target.split()
        if len(source) != len(labels):
            continue
        row = {"glottocode": example.lang, "translation": translation}
        for i, (token, label) in enumerate(zip(source, labels, strict=True)):
            prompt = word_prompt(row, " ".join(source[:i]), token, " ".join(source[i + 1:]))
            if eligible(prompt, label) and len(label.encode()) < 96:
                words.append(Example(prompt, label, example.lang))
    return words


class ContextRun(Run):
    def status(self, state, **details):
        save_json(self.path / "context-status.json", {"state": state, "updated": utc_now(),
                                                     "pid": os.getpid(), **details})


def extend_context(run, trainer, results, broad, target):
    report = run.path / "context-extension.json"
    checkpoint = run.path / results["word-lookup"]["training"]["config"]["initialize"]
    wide_result = run.path / "context-broad-result.json"
    if not wide_result.exists():
        available = min(3.5 * 3600, run.deadline - time.monotonic() - 30 * 60)
        if available < 10 * 60:
            raise SafeStop("Insufficient GPU time for contextual pretraining within the original window")
        model, stats = trainer.train("context-broad", broad, 32_000, available, sampling="rows",
                                     initialize=checkpoint)
        before_adaptation = trainer.evaluate_phase("context-broad", model, "word")
        save_json(wide_result, {**before_adaptation, "training": stats})
        del model
        gc.collect()
        trainer.torch.cuda.empty_cache()
    model, stats = trainer.train("context-target", target, 1500, 25 * 60,
                                 initialize=run.path / "context-broad.pt")
    metrics = trainer.evaluate_phase("context-target", model, "word")
    save_json(report, {
        "baseline": results["word-lookup"]["macro_mer"], "initial_checkpoint": checkpoint.name,
        "broad_word_examples": len(broad), "broad": json.loads(wide_result.read_text()),
        "adapted": {**metrics, "training": stats},
    })
    run.status("completed", macro_mer=metrics["macro_mer"])
    print(json.dumps({"word-lookup": results["word-lookup"]["macro_mer"],
                      "context-target": metrics["macro_mer"]}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--extend-context", action="store_true", help="Train a word-level transfer ablation")
    args = parser.parse_args()
    os.chdir(ROOT)
    path = args.run.resolve()
    if path.parent != ROOT / "experiments":
        parser.error("Select a run directly under experiments/")
    settings = json.loads((path / "settings.json").read_text())
    status = json.loads((path / "status.json").read_text())
    if status["state"] != "completed":
        parser.error("The training run must have completed")
    report = path / ("context-extension.json" if args.extend_context else "hybrid-dev.json")
    if report.is_file():
        print(report.read_text())
        return 0
    remaining = settings["start"] + settings["hours"] * 3600 - time.time()
    if remaining < (45 * 60 if args.extend_context else 180):
        parser.error("Insufficient time remains in the original GPU window")
    if os.environ.get("FIELD_MATTERS_HYBRID_TIMEOUT") != "1":
        seconds = remaining if args.extend_context else min(600, remaining)
        os.execvpe("timeout", ["timeout", "--kill-after=30s", f"{int(seconds) - 30}s",
                               sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]],
                   {**os.environ, "FIELD_MATTERS_HYBRID_TIMEOUT": "1"})

    with (ROOT / ".existing-set-a100.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if report.is_file():
            print(report.read_text())
            return 0
        gpu = check_resources()
        base = offline_model()
        cache = str(path / "cache")
        env = dict(CUDA_VISIBLE_DEVICES=gpu["uuid"], HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                   MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2",
                   TMPDIR=str(path / "tmp"), XDG_CACHE_HOME=cache, CUDA_CACHE_PATH=cache, HF_HOME=cache,
                   HF_HUB_CACHE=cache, HUGGINGFACE_HUB_CACHE=cache, TRANSFORMERS_CACHE=cache, TORCH_HOME=cache,
                   TRITON_CACHE_DIR=cache)
        os.environ.update(env)
        signal.signal(signal.SIGTERM, stop_requested)
        signal.signal(signal.SIGINT, stop_requested)
        results = json.loads((path / "results.json").read_text())
        run_type = ContextRun if args.extend_context else Run
        run = run_type(SimpleNamespace(resume=path, **{key: settings[key]
                                                       for key in ("micro_batch", "broad_limit", "smoke_only")}))
        data = prepare(ROOT, broad_limit=settings["broad_limit"] if args.extend_context else 1, seed=SEED)
        trained_data = json.loads((path / "data.json").read_text())
        assert all(data.manifest[name] == trained_data[name] for name in ("official_dev", "evaluator", "train", "dev", "test"))
        trainer = Trainer(run, data, base, gpu)
        run.guard()
        if args.extend_context:
            try:
                run.status("preparing")
                broad_words = contextual_examples(data.broad)
                if len(broad_words) < 10_000:
                    raise ValueError("Insufficient aligned broad training examples")
                print(f"Prepared {len(broad_words)} aligned word examples from approved train", flush=True)
                extend_context(run, trainer, results, broad_words, data.word)
            except BaseException as error:
                run.status("stopped" if isinstance(error, SafeStop) else "failed", reason=str(error))
                raise
            return 0
        candidate_names = ("full-direct", "warm-target", "warm-target-by-rows", "full-by-rows")
        model_name = min((name for name in candidate_names if name in results and (path / f"{name}.pt").is_file()),
                         key=lambda name: results[name]["macro_mer"])
        model = trainer.model("full", initialize=path / f"{model_name}.pt")
        answers, diagnostics = trainer.generate(model, [sentence_prompt(row) for row in data.dev], max_new_tokens=448)
        predictions, changes = combine(data, answers)
        metrics = {"lookup": evaluate(data, lookup(data)),
                   **{key: evaluate(data, output) for key, output in predictions.items()}}
        save_json(report, {"source_model": model_name, "source_dev_mer": results[model_name]["macro_mer"],
                           "diagnostics": diagnostics, "changes": changes, "metrics": metrics,
                           "peak_gpu_gib": trainer.torch.cuda.max_memory_allocated() / 2**30})
        print(json.dumps({key: value["macro_mer"] for key, value in metrics.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
