"""Adapt PolyGloss on the frozen Pamiri training split and evaluate on the original holdouts."""

import argparse
import gc
import random
import re
import runpy
import time
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.compare_byt5_mac import LEARNING_RATE, LORA_RANK
from scripts.evaluate_polygloss_new_set import (
    BEAMS, MAX_LENGTH, MODEL_DIR, REVISION, WEIGHTS_SHA256, decode, glosses_only, prompt,
)
from scripts.evaluate_shughni_lookup import Sentence, aligned_words, form_key
from scripts.evaluate_shughni_polygloss_dictionary import (
    EVALUATOR_FILE, PIVOT, ROOT, SHUGHNI, SURPRISE, Generator, corpus, dictionary,
    interpolate, pivot_available, read_csv, read_json, sha256, text_key,
)
from scripts.existing_set_data import Example
from scripts.mac_training_ablation import fit
from scripts.run_existing_set import SEED, log, save_json
from scripts.run_new_set_byt5 import LocalByT5

CONTROL = ROOT / "experiments/shughni-polygloss-dictionary-20261211"
MORPHEME_BOUNDARY = re.compile("([-=])")
MAX_BYTES = MAX_LENGTH - 2


def joint_target(sentence):
    words = aligned_words(sentence)
    if not words:
        return None
    target = []
    for segmentation, (_, word_gloss) in zip(
        (word for word in sentence.segmentation.split() if text_key(word)), words, strict=True,
    ):
        segments = MORPHEME_BOUNDARY.split(segmentation)[::2]
        glosses = MORPHEME_BOUNDARY.split(word_gloss)
        if len(segments) != len(glosses[::2]) or any(
            not part or "(" in part or ")" in part for part in segments + glosses[::2]
        ):
            return None
        word = f"{glosses[0]}({segments[0]})"
        for boundary, gloss, segment in zip(glosses[1::2], glosses[2::2], segments[1:], strict=True):
            word += f"{boundary}{gloss}({segment})"
        target.append(word)
    result = " ".join(target)
    if gloss_string_to_word_glosses(glosses_only(result)) != [gloss for _, gloss in words]:
        raise ValueError(f"The interleaved target does not recover its gold glosses: {sentence.index}")
    return result


def input_row(index, row):
    return {**row, "id": f"pamiri_{index}", "language": "Shughni",
            "glottocode": SHUGHNI, "metalanguage": "Russian"}


def prepare():
    control = read_json(CONTROL / "report.json")
    archive = CONTROL / "predictions.json"
    if sha256(archive) != control["predictions_sha256"] or any(
        sha256(ROOT / name) != digest for name, digest in control["input_sha256"].items()
    ):
        raise ValueError("The previous experiment inputs or outputs have changed")
    saved = read_json(archive)
    dev, test = (read_csv(SURPRISE / name) for name in ("dev_shughni.csv", "shughni_test.csv"))
    if [row["id"] for row in dev] != saved["official_dev"]["rows"]:
        raise ValueError("Official dev rows differ from the previous experiment")
    entries, excluded = corpus(dev, test)
    train = set(control["train_articles"])
    held = set(control["heldout_articles"])
    if excluded != control["excluded_articles"] or train & (held | set(excluded)) or (len(train), len(held)) != (74, 19):
        raise ValueError("The whole-text split differs from the previous experiment")
    held_rows = []
    for row in saved["heldout_texts"]["rows"]:
        index = int(row["id"].removeprefix("pamiri_"))
        title, source = entries[index]
        if title != row["article"] or title not in held:
            raise ValueError("Held-out row differs from the previous experiment")
        held_rows.append(input_row(index, source))
    training, targets, training_sentences = [], [], []
    for index, (title, row) in enumerate(entries):
        if title in train:
            sentence = Sentence(index, title, row["transcription"], row["segmentation"], row["glosses"])
            training_sentences.append(sentence)
            if target := joint_target(sentence):
                training.append(input_row(index, row))
                targets.append(target)
    lexicon, summary = dictionary(training_sentences)
    if len(training_sentences) != 410 or len(held_rows) != 113 or summary != control["dictionary"]:
        raise ValueError("Training rows, evaluation rows or dictionary changed")
    return control, saved, training, targets, {"official_dev": dev, "heldout_texts": held_rows}, lexicon


def unknown_words(rows, lexicon, predictions):
    """Compare all systems on the same unseen positions with a verified gold alignment."""
    unknown_total = 0
    samples = []
    for i, row in enumerate(rows):
        words = [word for word in row["transcription"].split() if text_key(word)]
        unknown = [j for j, word in enumerate(words) if form_key(word) not in lexicon]
        unknown_total += len(unknown)
        aligned = aligned_words(Sentence(i, "", row["transcription"], row["segmentation"], row["glosses"]))
        if not aligned:
            continue
        variants = {name: gloss_string_to_word_glosses(lines[i]) for name, lines in predictions.items()}
        if any(len(groups) != len(words) for groups in variants.values()):
            raise ValueError(f"A word-aligned prediction does not match its source: {row['id']}")
        for j in unknown:
            samples.append({"id": row["id"], "position": j, "gold": aligned[j][1],
                            "predictions": {name: groups[j] for name, groups in variants.items()}})
    return unknown_total, samples


def metrics_for_split(scorer, rows, variants, lexicon):
    gold = [row["glosses"] for row in rows]
    sentence_metrics = {name: scorer(answers, gold) for name, answers in variants.items()}
    total, samples = unknown_words(rows, lexicon, {name: variants[name] for name in (
        "frozen_hybrid", "adapted_aligned", "adapted_hybrid",
    )})
    gold = [sample["gold"] for sample in samples]
    metrics = {}
    for name in samples[0]["predictions"] if samples else ():
        answers = [sample["predictions"][name] for sample in samples]
        metrics[name] = {**scorer(answers, gold), "exact": sum(a == g for a, g in zip(answers, gold, strict=True))}
    return {"sentences": sentence_metrics, "out_of_dictionary": {
        "source_positions": total, "scored_positions": len(samples), "metrics": metrics,
    }}, samples


def translate_datasets(train, evaluation, archived_pivots, minutes, reuse):
    datasets = {**evaluation, "train": train}
    if reuse is not None:
        pivots = read_json(reuse)
        if set(pivots) != set(datasets) or any(
            [row["id"] for row in datasets[split]] != [row["id"] for row in pivots[split]] for split in datasets
        ):
            raise ValueError("Saved translations do not match the audited row IDs")
        return {
            split: [{**row, "translation": pivot["translation"], "metalanguage": pivot["metalanguage"]}
                    for row, pivot in zip(rows, pivots[split], strict=True)]
            for split, rows in datasets.items()
        }

    qwen = Generator(minutes, 8)
    queries = {
        "official_dev": [{**row, "translation": translation, "metalanguage": "English"} for row, translation in
                         zip(evaluation["official_dev"], archived_pivots["pivot_translations"], strict=True)],
        "heldout_texts": pivot_available(qwen, evaluation["heldout_texts"]),
        "train": pivot_available(qwen, train),
    }
    torch = qwen.torch
    del qwen
    gc.collect()
    torch.mps.empty_cache()
    return queries


def training_batches(examples, epochs, batch_size):
    rng = random.Random(SEED)
    ordered = sorted(examples, key=lambda example: len(example.prompt.encode()) + len(example.target.encode()))
    length_batches = [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
    batches = []
    for _ in range(epochs):
        rng.shuffle(length_batches)
        batches.extend(length_batches)
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--minutes", type=int, default=20)
    parser.add_argument("--reuse-pivots", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if min(args.epochs, args.batch_size, args.minutes) < 1 or ROOT / "experiments" not in directory.parents or directory.exists():
        parser.error("Use positive limits and a new directory under experiments")

    started = time.monotonic()
    control, saved, train, targets, evaluation, lexicon = prepare()
    base = MODEL_DIR / "snapshots" / REVISION
    if sha256(base / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Cached PolyGloss weights differ from the pinned checkpoint")
    archived_pivots = read_json(PIVOT / "dev-predictions.json")
    if archived_pivots["ids"]["shughni"] != saved["official_dev"]["rows"]:
        raise ValueError("English translation references differ from the previous experiment")
    directory.mkdir()
    save_json(directory / "status.json", {"phase": "translation"})
    log(f"Shughni: {len(train)} interleaved targets from the previous training split")
    queries = translate_datasets(train, evaluation, archived_pivots, args.minutes, args.reuse_pivots)
    train_queries = queries.pop("train")
    save_json(directory / "pivots.json", {split: [
        {key: row[key] for key in ("id", "translation", "metalanguage")} for row in rows
    ] for split, rows in {**queries, "train": train_queries}.items()})

    examples, train_ids = [], []
    for row, target in zip(train_queries, targets, strict=True):
        query = prompt(row)
        if max(len(query.encode()), len(target.encode())) <= MAX_BYTES:
            examples.append(Example(query, target, SHUGHNI))
            train_ids.append(row["id"])
    save_json(directory / "train-index.json", train_ids)
    batches = training_batches(examples, args.epochs, args.batch_size)
    log(f"Training on {len(examples)} rows, {args.epochs} epochs, {len(batches)} updates")
    save_json(directory / "status.json", {"phase": "training", "steps": len(batches)})
    inference = LocalByT5(directory, args.minutes, base=base)
    adapter = directory / "adapter"
    training = fit(inference, base, adapter, batches)

    full_results, predictions, oov = {}, {}, {}
    scorer = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]
    for split, rows in evaluation.items():
        old = saved[split]["predictions"]
        frozen, _, _ = decode(directory, queries[split], 12, args.minutes)
        # The old control used the archived raw-Russian PolyGloss output as the official-dev fallback.
        fallback = (archived_pivots["predictions"]["shughni"]["polygloss"] if split == "official_dev"
                    else [row["transcription"] for row in rows])
        reproduced, _, _ = interpolate(rows, frozen, lexicon, fallback)
        if any(reproduced[name] != old[name] for name in ("polygloss", "hybrid")):
            raise ValueError(f"Frozen PolyGloss or hybrid predictions did not reproduce on {split}")
        generated, _, peak = decode(directory, queries[split], 12, args.minutes, adapter=adapter)
        adapted, _, counts = interpolate(rows, generated, lexicon, fallback)
        variants = {
            "frozen_polygloss": old["polygloss"], "frozen_hybrid": old["hybrid"],
            "adapted_polygloss": adapted["polygloss"], "adapted_aligned": adapted["word_aligned_polygloss"],
            "adapted_hybrid": adapted["hybrid"],
        }
        evaluated, oov[split] = metrics_for_split(scorer, rows, variants, lexicon)
        if evaluated["sentences"]["frozen_hybrid"] != control["metrics"][split]["hybrid"]:
            raise ValueError(f"Archived baseline MER did not reproduce on {split}")
        full_results[split] = {**evaluated, "alignment": counts, "sampled_inference_peak_mps_gib": peak,
                               "generation": {"completed": sum(row["completed"] for row in generated),
                                              "rows": len(rows)}}
        predictions[split] = {"rows": saved[split]["rows"], "predictions": variants, "adapted_raw": generated}
        log(f"{split}: { {name: round(value['MER'], 6) for name, value in evaluated['sentences'].items()} }")
    save_json(directory / "predictions.json", predictions)
    save_json(directory / "oov-predictions.json", oov)
    files = [directory / name for name in ("predictions.json", "oov-predictions.json", "pivots.json", "train-index.json")]
    files.extend([adapter / "adapter_model.safetensors", adapter / "adapter_config.json"])
    report = {
        "scope": "internal Pamiri Online research", "base": control["models"]["polygloss"],
        "control_report_sha256": sha256(CONTROL / "report.json"), "input_sha256": control["input_sha256"],
        "training": {**training, "epochs": args.epochs, "candidate_rows": len(train), "rows": len(examples),
                     "examples_seen": sum(map(len, batches)), "learning_rate": LEARNING_RATE, "rank": LORA_RANK,
                     "source_texts": len(control["train_articles"]),
                     "sampled_peak_mps_gib": inference.peak_bytes / 2**30},
        "generation": {"beams": BEAMS, "max_length": MAX_LENGTH}, "evaluations": full_results,
        "artifact_sha256": {str(f.relative_to(directory)): sha256(f) for f in files},
        "elapsed_seconds": time.monotonic() - started,
    }
    save_json(directory / "report.json", report)
    save_json(directory / "status.json", {"state": "completed", "scope": "internal"})


if __name__ == "__main__":
    main()
