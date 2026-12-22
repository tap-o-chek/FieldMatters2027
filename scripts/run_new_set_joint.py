"""Train clean word-level segmentation and glossing for new_set on Apple MPS."""

import argparse
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import ROOT, TEST_FILE, count_forms, load_data
from scripts.compare_byt5_mac import LEARNING_RATE, LORA_RANK, MODELS, WEIGHT_HASHES, sample_batches
from scripts.compare_existing_set_hybrids import word_positions
from scripts.evaluate_mukri_byt5_transfer import CENTRAL, MUKRI, transfer_data
from scripts.evaluate_new_set_external import NEAR_MIN_LENGTH, NEAR_THRESHOLD, overlap, transcript_key
from scripts.existing_set_data import MAX_INPUT, Example, sha256, text_key
from scripts.mac_decode_ablation import read_json
from scripts.mac_training_ablation import fit, model_from_adapter
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import CACHE, MODEL, LocalByT5, aligned_groups, prepare_examples, prepare_output, prompt_for
from scripts.run_new_set_qwen import evaluate, package_predictions

EXPERIMENTS = ROOT / "experiments"
SUBMITTED = EXPERIMENTS / "new-set-even-mukri-20261210"
POLYGLOSS = EXPERIMENTS / "polygloss-new-set-20261209"
MORPHEME_BREAK = re.compile(r"[-=]")
JOIN = "|"
GLOSS_ONLY = "gloss_only"
JOINT = "joint_then_gloss"


def clean_train(train, dev, test):
    references = {"dev": defaultdict(set), "test": defaultdict(set)}
    for split, rows in (("dev", dev), ("test", test)):
        for row in rows:
            references[split][row["glottocode"]].add(transcript_key(row["transcription"]))
    retained, excluded = {}, []
    for key, row in train.items():
        language = row["glottocode"]
        value = transcript_key(row["transcription"])
        matches = {split: match for split, languages in references.items()
                   if (match := overlap(value, languages[language]))}
        if matches:
            excluded.append({"language": language, "source": row["source"], "id": row["id"], "matches": matches})
        else:
            retained[key] = row
    return retained, excluded


def joint_prompt(prompt):
    return prompt.replace("gloss word ", "segment and gloss ", 1)


def valid_pair(surface, segment, gloss):
    parts = MORPHEME_BREAK.split(segment)
    return (len(parts) == len(MORPHEME_BREAK.split(gloss))
            and all(parts) and bool(text_key(surface))
            and text_key(segment) == text_key(surface)
            and len(gloss_string_to_word_glosses(gloss)) == 1)


def joint_examples(rows):
    examples = []
    for row in rows:
        segments = (row.get("segmentation") or "").split()
        words = row["transcription"].split()
        positions = word_positions(words)
        if len(segments) == len(words):
            segments = [segments[i] for i in positions]
        else:
            segments = [segments[i] for i in word_positions(segments)]
        if len(segments) != len(positions):
            continue
        groups = aligned_groups(row)
        for i, segmentation in zip(positions, segments, strict=True):
            gloss = groups.get(i, "")
            if not gloss or JOIN in gloss or JOIN in segmentation or not valid_pair(words[i], segmentation, gloss):
                continue
            original = prompt_for(row, words, i)
            answer = f"{segmentation}{JOIN}{gloss}"
            if original and len(joint_prompt(original).encode()) < MAX_INPUT and len(answer.encode()) < 96:
                examples.append(Example(joint_prompt(original), answer, row["glottocode"]))
    return examples


def decode(inference, model, rows, exact, folded, trained, phase, joint_languages):
    fixed, pending, coverage = prepare_output(rows, exact, folded, trained)
    copied = [" ".join(words) for words in fixed]
    joint_answers = {}
    requested = [(i, j, joint_prompt(prompt)) for i, j, prompt in pending
                 if rows[i]["glottocode"] in joint_languages and len(joint_prompt(prompt).encode()) < MAX_INPUT]
    for (i, j, _), answer in zip(
            requested, inference.generate(model, [p for _, _, p in requested], f"{phase}_joint"), strict=True):
        stats = coverage[rows[i]["glottocode"]]
        stats["joint_requested"] += 1
        if answer is None or answer.count(JOIN) != 1:
            continue
        segment, gloss = answer.split(JOIN)
        if gloss and valid_pair(fixed[i][j], segment, gloss):
            joint_answers[i, j] = gloss
            stats["joint_accepted"] += 1
    for (i, j, _), answer in zip(
            pending, inference.generate(model, [p for _, _, p in pending], f"{phase}_gloss"), strict=True):
        if answer and JOIN not in answer:
            fixed[i][j] = answer
            coverage[rows[i]["glottocode"]]["gloss_only_accepted"] += 1
    plain = [" ".join(words) for words in fixed]
    for (i, j), gloss in joint_answers.items():
        coverage[rows[i]["glottocode"]]["joint_changed_gloss"] += gloss != fixed[i][j]
        fixed[i][j] = gloss
    return {"clean_lookup": copied, GLOSS_ONLY: plain, JOINT: [" ".join(words) for words in fixed]}, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--minutes", type=int, default=60)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if min(args.steps, args.batch_size, args.minutes) < 1 or EXPERIMENTS not in directory.parents or directory.exists():
        parser.error("Use positive limits and a new directory under experiments")
    started = time.monotonic()
    dev, test, train, _, files = load_data()
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in files}
    train, removed = clean_train(train, dev, test)
    if not {"japhug_train_sent_2637", "imtvault_langsci295-ffb59733a3"} <= {r["id"] for r in removed}:
        raise ValueError("The expected Japhug exclusions did not reproduce")
    gloss_examples, exact, folded, _ = prepare_examples(train, count_forms(train))
    transfer, provenance, transfer_inputs = transfer_data()
    gloss_examples.extend(Example(e.prompt.replace(f"gloss word {CENTRAL}:", f"gloss word {MUKRI}:", 1), e.target, MUKRI)
                          for e in transfer)
    joint = joint_examples(train.values())
    plain_counts = Counter(e.lang for e in gloss_examples)
    joint_counts = Counter(e.lang for e in joint)
    if not joint or not transfer:
        raise ValueError("Expected joint supervision and Central Kurdish transfer examples")
    log(f"Clean train: {len(train)} rows; {len(removed)} excluded; gloss pairs {dict(plain_counts)}; joint pairs {dict(joint_counts)}")
    if args.audit_only:
        return
    weights = sha256(CACHE / "pytorch_model.bin")
    if weights != WEIGHT_HASHES["base"]:
        raise ValueError("Local ByT5-base weights differ from the pinned checkpoint")
    prior = read_json(SUBMITTED / "dev-predictions.json")
    row_keys = [{k: r[k] for k in ("id", "glottocode")} for r in dev]
    if prior["rows"] != row_keys or len(dev) != 752:
        raise ValueError("The previous dev rows differ from the current templates")
    comparison = read_json(POLYGLOSS / "dev-predictions.json")
    indices = [r["dev_index"] for r in comparison]
    if len(set(indices)) != 161 or any(row["id"] != dev[i]["id"] or row["glottocode"] != dev[i]["glottocode"]
                                      for i, row in zip(indices, comparison, strict=True)):
        raise ValueError("The 161-row comparison subset changed")
    subset = [dev[i] for i in indices]
    fixed_polygloss = [row["lookup_plus_polygloss"] for row in comparison]
    directory.mkdir()
    save_json(directory / "exclusions.json", removed)
    save_json(directory / "status.json", {"state": "training", "steps": args.steps})
    batches = sample_batches(gloss_examples + joint, args.steps, args.batch_size, language_exponent=0.25)
    inference = LocalByT5(directory, args.minutes)
    adapter = directory / "adapter"
    training = fit(inference, CACHE, adapter, batches)
    model = model_from_adapter(inference, CACHE, adapter)
    predictions, coverage = decode(inference, model, dev, exact, folded, plain_counts, "dev", joint_counts)
    predictions["previous_submission"] = prior["adapted"]
    full = {key: evaluate(dev, group) for key, group in predictions.items()}
    paired = {key: evaluate(subset, [group[i] for i in indices]) for key, group in predictions.items()}
    paired["polygloss_reference"] = evaluate(subset, fixed_polygloss)
    reference = paired["previous_submission"]
    candidates = [name for name in (GLOSS_ONLY, JOINT)
                  if full[name]["macro_mer"] < full["previous_submission"]["macro_mer"]
                  and paired[name]["macro_mer"] < reference["macro_mer"]
                  and sum(metrics["MER"] < reference["languages"][lang]["MER"]
                          for lang, metrics in paired[name]["languages"].items()) >= 2]
    selected = min(candidates, key=lambda name: paired[name]["macro_mer"], default=None)
    report = {
        "model": MODEL, "revision": MODELS["base"], "base_sha256": weights,
        "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "training": {**training, "learning_rate": LEARNING_RATE, "lora_rank": LORA_RANK, "language_exponent": 0.25},
        "input_sha256": {**inputs, **transfer_inputs}, "transfer": provenance,
        "overlap": {"threshold": NEAR_THRESHOLD, "min_characters": NEAR_MIN_LENGTH, "excluded": len(removed)},
        "training_rows": Counter(row["glottocode"] for row in train.values()),
        "gloss_examples": plain_counts, "joint_examples": joint_counts, "dev_coverage": coverage,
        "full_dev_metrics": full, "paired_dev_metrics": paired, "paired_dev_indices": indices, "selected": selected,
    }
    save_json(directory / "dev-predictions.json", {"rows": row_keys, "predictions": predictions})
    report["dev_predictions_sha256"] = sha256(directory / "dev-predictions.json")
    save_json(directory / "report.json", report)
    log(f"Macro MER on 161 rows: { {name: round(value['macro_mer'], 5) for name, value in paired.items()} }; selected {selected}")
    if selected:
        outputs, stats = decode(inference, model, test, exact, folded, plain_counts, "test", joint_counts)
        if sha256(TEST_FILE) != inputs[str(TEST_FILE.relative_to(ROOT))]:
            raise ValueError("The test template changed during generation")
        report["output_sha256"] = package_predictions(directory, test, outputs[selected])
        report["test_coverage"] = stats
    report.update(sampled_peak_mps_gib=inference.peak_bytes / 2**30, elapsed_seconds=time.monotonic() - started)
    save_json(directory / "report.json", report)
    save_json(directory / "status.json", {"state": "completed", "selected": selected, "zip_exported": bool(selected)})


if __name__ == "__main__":
    main()
