#!/usr/bin/env python3
"""Adapt word-level ByT5 on train pairs recovered by removing standalone punctuation."""

import argparse
import fcntl
import json
import os
import signal
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import scripts.run_existing_set as core
from scripts.compare_existing_set_hybrids import word_positions
from scripts.existing_set_data import Example, eligible, evaluate, known, prepare, word_prompt
from scripts.refine_existing_set import configure, project, requests


def expanded_words(data):
    additional = []
    counts = defaultdict(Counter)
    by_language = Counter()
    for example in data.target:
        text, _, translation = example.prompt.removeprefix(f"gloss {example.lang}: ").partition("\ntranslation: ")
        words, glosses = text.split(), example.target.split()
        if len(words) == len(glosses):
            continue
        src, dst = word_positions(words), word_positions(glosses)
        if not src or len(src) != len(dst):
            continue
        pairs = [(words[i], glosses[j]) for i, j in zip(src, dst, strict=True)]
        original = data.lexicon[example.lang]
        anchors = [(known(original, word), gloss) for word, gloss in pairs]
        # Require evidence from the existing train lexicon and reject any contradictory anchor.
        matches = [candidate == gloss for candidate, gloss in anchors if candidate is not None]
        if not matches or not all(matches):
            continue
        row = {"glottocode": example.lang, "translation": translation}
        for i, (_, gloss) in zip(src, pairs, strict=True):
            word = words[i]
            prompt = word_prompt(row, " ".join(words[:i]), word, " ".join(words[i + 1:]))
            if not eligible(prompt, gloss) or len(gloss.encode()) >= 96:
                continue
            additional.append(Example(prompt, gloss, example.lang))
            by_language[example.lang] += 1
            if known(original, word) is None:
                key = unicodedata.normalize("NFC", word).casefold()
                counts[(example.lang, key)][gloss] += 1
    consensus = {key: next(iter(options)) for key, options in counts.items()
                 if len(options) == 1 and sum(options.values()) >= 2}
    return additional, consensus, dict(by_language)


def lexical_backoff(data, refined, additions):
    positions, originals, _, _, baseline = requests(data, data.dev)
    if refined["positions"] != [list(position) for position in positions]:
        raise ValueError("Dev word positions differ from the recorded prediction file")
    replacements = [additions.get((data.dev[i]["glottocode"], unicodedata.normalize("NFC", word).casefold()))
                    for (i, _), word in zip(positions, originals, strict=True)]
    variants = {}
    for name, prediction in refined["outputs"].items():
        chosen = [new or old for new, old in zip(replacements, prediction, strict=True)]
        variants[name] = evaluate(data, project(baseline, positions, chosen))
    return {"replaced_words": sum(word is not None for word in replacements), "metrics": variants}


def experiment_dir(path, root):
    path = path.resolve()
    if path.parent != root or not path.is_dir():
        raise ValueError(f"Expected an existing directory directly under {root}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original completed training run")
    parser.add_argument("--review", type=Path, help="Apply expanded lexicon to existing dev word predictions on CPU")
    parser.add_argument("--train", action="store_true", help="Run 1500 more updates on one free A100")
    args = parser.parse_args()
    os.chdir(core.ROOT)
    root = (core.ROOT / "experiments").resolve()
    if not root.is_relative_to(core.ROOT):
        parser.error("Experiment root must stay inside the project")
    source = experiment_dir(args.source, root)
    data = prepare(core.ROOT, broad_limit=1, seed=core.SEED)
    hashes = json.loads((source / "data.json").read_text())
    if any(hashes[key] != data.manifest[key] for key in ("official_dev", "evaluator", "train", "dev", "test")):
        raise ValueError("Input files differ from the original audit")
    extra, additions, counts = expanded_words(data)
    audit = {"additional_examples": len(extra), "examples_by_language": counts, "additional_lexicon_forms": len(additions)}
    print(json.dumps(audit), flush=True)
    if args.review:
        reviewed = experiment_dir(args.review, root)
        path = reviewed / "expanded-lookup-dev.json"
        if path.exists():
            print(path.read_text(), end="")
        else:
            saved = json.loads((reviewed / "dev-word-choices.json").read_text())
            result = {**audit, **lexical_backoff(data, saved, additions)}
            core.save_json(path, result)
            print(json.dumps({name: model["macro_mer"] for name, model in result["metrics"].items()}))
    if not args.train:
        return
    signal.signal(signal.SIGTERM, core.stop_requested)
    signal.signal(signal.SIGINT, core.stop_requested)
    with (core.ROOT / ".existing-set-a100.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        core.check_resources()
        args_run = SimpleNamespace(resume=None, hours=2, micro_batch=4, broad_limit=1, smoke_only=False)
        run = core.Run(args_run)
        core.log(f"Run folder {run.path}")
        try:
            _, gpu, base = configure(run.path, "cuda")
            trainer = core.Trainer(run, data, base, gpu)
            checkpoint = source / "word-lookup.pt"
            model, training = trainer.train("word-expanded", data.word + extra, 1500, 50 * 60,
                                            initialize=checkpoint, learning_rate=1.5e-5)
            metrics = trainer.evaluate_phase("word-expanded", model, "word")
            result = {"source": str(source.relative_to(core.ROOT)), "training": training, **audit, **metrics}
            core.save_json(run.path / "word-expanded-result.json", result)
            run.status("completed", macro_mer=metrics["macro_mer"])
        except BaseException as error:
            run.status("stopped" if isinstance(error, core.SafeStop) else "failed", reason=str(error))
            raise


if __name__ == "__main__":
    main()
