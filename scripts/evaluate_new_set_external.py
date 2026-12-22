"""Audit public sources and measure their contribution on the frozen new_set dev."""

import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import POLYGLOSS, ROOT, count_forms, load_data
from scripts.compare_byt5_mac import LEARNING_RATE, WEIGHT_HASHES, sample_batches
from scripts.compare_existing_set_hybrids import accent_key, word_positions
from scripts.existing_set_data import TEXT_COLUMNS, Example, corpus_rows, sha256, text_key
from scripts.mac_training_ablation import fit, model_from_adapter
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import (
    CACHE, LocalByT5, apply_model, prepare_examples, prepare_output, prompt_for,
)
from scripts.run_new_set_qwen import evaluate, form_key

SOURCES = ROOT / "data/new_set_external"
BASELINE = ROOT / "experiments/new-set-byt5-balanced-20261210"
EVEN, AMIS, TSOU, MUKRI = "even1260", "amis1246", "tsou1248", "mukr1239"
NEAR_THRESHOLD = 0.92
NEAR_MIN_LENGTH = 12


def archive_rows(archive, suffix):
    member, = [name for name in archive.namelist() if name.endswith("/" + suffix)]
    with archive.open(member) as file:
        yield from csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig"))


def transcript_key(value):
    return text_key(accent_key(value))


def overlap(value, references):
    if not value:
        return None
    if value in references:
        return "exact"
    if len(value) >= NEAR_MIN_LENGTH:
        for other in references:
            if len(other) < NEAR_MIN_LENGTH:
                continue
            comparison = SequenceMatcher(None, value, other, autojunk=False)
            if (comparison.real_quick_ratio() >= NEAR_THRESHOLD and comparison.quick_ratio() >= NEAR_THRESHOLD
                    and comparison.ratio() >= NEAR_THRESHOLD):
                return "near"
    return None


def language_keys(rows, language):
    return {transcript_key(row["transcription"]) for row in rows if row["glottocode"] == language} - {""}


def even_data(path, references, allowed):
    with ZipFile(path) as archive:
        rows = list(archive_rows(archive, "sentences.csv"))
    if len({row["ID"] for row in rows}) != len(rows) or any(not row["Text_ID"] for row in rows):
        raise ValueError("Even CLDF must have unique utterance IDs and known source text IDs")
    stats = Counter(source_sentences=len(rows), source_texts=len({row["Text_ID"] for row in rows}))
    blocked = set()
    for row in rows:
        key = transcript_key(row["Primary_Text"])
        for split, keys in references.items():
            if match := overlap(key, keys):
                stats[f"{split}_{match}"] += 1
                blocked.add(row["Text_ID"])
    stats["blocked_texts"] = len(blocked)

    seen = set(allowed)
    examples, retained = [], []
    entries = defaultdict(set)
    for row in rows:
        if row["Text_ID"] in blocked:
            stats["blocked_sentences"] += 1
            continue
        key = transcript_key(row["Primary_Text"])
        words = row["Primary_Text"].split()
        morphs = row["Analyzed_Word"].split("\t")
        glosses = row["Gloss"].split("\t")
        positions = word_positions(words)
        if len(positions) != len(morphs) or len(morphs) != len(glosses):
            stats["unaligned_sentences"] += 1
            continue
        if not key or key in seen:
            stats["duplicate_sentences"] += 1
            continue
        aligned = 0
        context = {"glottocode": EVEN, "translation": row["Translated_Text"]}
        for j, segment, gloss in zip(positions, morphs, glosses, strict=True):
            gloss = gloss.strip()
            if (text_key(words[j]) != text_key(segment) or not text_key(segment)
                    or len(gloss.split()) != 1 or len(gloss.encode()) >= 96
                    or len(gloss_string_to_word_glosses(gloss)) != 1):
                continue
            prompt = prompt_for(context, words, j)
            if prompt:
                entries[lexical_key(words[j])].add(gloss)
                examples.append(Example(prompt, gloss, EVEN))
                aligned += 1
        if aligned:
            seen.add(key)
            retained.append({"id": row["ID"], "text_id": row["Text_ID"], "word_pairs": aligned})
    stats.update(accepted_sentences=len(retained), accepted_word_pairs=len(examples),
                 accepted_texts=len({row["text_id"] for row in retained}))
    return entries, examples, stats, retained


def audit_mukri(paths, references):
    stats = {}
    for path in paths:
        text_headers = [line.removeprefix("# text = ") for line in path.read_text().splitlines()
                        if line.startswith("# text = ")]
        counts = Counter(sentences=len(text_headers))
        for split, keys in references.items():
            for transcript in text_headers:
                if match := overlap(transcript_key(transcript), keys):
                    counts[f"{split}_{match}"] += 1
        stats[path.name] = counts
    if sum(counts["sentences"] for counts in stats.values()) != 138:
        raise ValueError("Expected 138 sentences in the pinned Mukri UD source")
    return stats


def lexical_key(value):
    return form_key(value.strip('.,!?…:;"“”«»()[]{}')).replace("’", "'")


def simple_definition(value):
    value = value.casefold().removeprefix("to ").removeprefix("a ").removeprefix("an ").removeprefix("the ")
    return ".".join(value.split()) if re.fullmatch(r"[a-z]+(?: [a-z]+){0,2}", value) else None


def amis_dictionary(path):
    entries = defaultdict(set)
    with ZipFile(path) as archive:
        for name in archive.namelist():
            parts = PurePosixPath(name).parts
            if len(parts) != 2 or not re.fullmatch(r"[0a-z]\.txt", parts[-1]):
                continue
            text = archive.read(name).decode("utf-8-sig")
            for block in re.split(r"\n[ \t]*\n", text):
                lines = [line for line in block.splitlines() if line and not line.startswith(("#", " ", "\t", "=>"))]
                if len(lines) != 3 or not re.fullmatch(r"[a-z'^-]+", lines[0]):
                    continue
                # Use a headword's single short English definition. Indented examples are ignored.
                if definition := simple_definition(lines[1].strip()):
                    entries[lexical_key(lines[0])].add(definition)
    return entries


def tsou_dictionary(path):
    entries = defaultdict(set)
    with ZipFile(path) as archive:
        varieties = {row["ID"] for row in archive_rows(archive, "cldf/languages.csv")
                     if row["Glottocode"] == TSOU and "proto" not in row["Name"].casefold()}
        meanings = {row["ID"]: simple_definition(row["Name"].strip())
                    for row in archive_rows(archive, "cldf/parameters.csv")}
        for row in archive_rows(archive, "cldf/forms.csv"):
            if (row["Language_ID"] in varieties and re.fullmatch(r"[a-zA-Zʼ'’ʔ-]+", row["Form"])
                    and (definition := meanings[row["Parameter_ID"]])):
                entries[lexical_key(row["Form"])].add(definition)
    return entries


def lexical_arm(dev, predictions, pending, entries):
    tokens = [answer.split() for answer in predictions]
    changes = Counter()
    lexicons = {
        lang: {word: next(iter(choices)) for word, choices in mapping.items() if word and len(choices) == 1}
        for lang, mapping in entries.items()
    }
    for i, j, _ in pending:
        row = dev[i]
        lang = row["glottocode"]
        word = lexical_key(row["transcription"].split()[j])
        if guess := lexicons.get(lang, {}).get(word):
            changes[lang] += tokens[i][j] != guess
            tokens[i][j] = guess
    return [" ".join(line) for line in tokens], changes, {lang: len(lex) for lang, lex in lexicons.items()}


def train_even(directory, dev, pending, archived, allowed_pairs, external_pairs, steps, initial, *, mixed):
    if (sha256(CACHE / "pytorch_model.bin") != WEIGHT_HASHES["base"]
            or initial["base_sha256"] != WEIGHT_HASHES["base"]
            or sha256(BASELINE / "adapter/adapter_model.safetensors") != initial["adapter_sha256"]):
        raise ValueError("Local ByT5 does not match the frozen checkpoint")
    inf = LocalByT5(directory, minutes=10)
    indices = [i for i, row in enumerate(dev) if row["glottocode"] == EVEN]
    rows = [dev[i] for i in indices]
    local_index = {i: j for j, i in enumerate(indices)}
    requests = [(local_index[i], j, prompt) for i, j, prompt in pending if i in local_index]
    predictions, runs = {}, {}
    allowed_batches = sample_batches(allowed_pairs, steps, 8)
    if mixed:
        external_batches = sample_batches(external_pairs, steps, 8)
        replay = [local[:4] + external[:4] for local, external in zip(allowed_batches, external_batches, strict=True)]
        configurations = [("even_mixed_replay", replay, 0.5)]
    else:
        external = sample_batches(allowed_pairs + external_pairs, steps, 8)
        configurations = [("even_more_steps", allowed_batches, 0.0),
                          ("even_more_steps_external", external,
                           len(external_pairs) / (len(allowed_pairs) + len(external_pairs)))]
    for name, batches, external_share in configurations:
        adapter = directory / name
        runs[name] = fit(inf, CACHE, adapter, batches, initial_adapter=BASELINE / "adapter")
        runs[name]["learning_rate"] = LEARNING_RATE
        runs[name]["available_original_pairs"] = len(allowed_pairs)
        runs[name]["available_external_pairs"] = len(external_pairs) if external_share else 0
        runs[name]["external_sampling_share"] = external_share
        runs[name]["adapter_sha256"] = sha256(adapter / "adapter_model.safetensors")
        by_position = [archived[i].split() for i in indices]
        model = model_from_adapter(inf, CACHE, adapter)
        updated = apply_model(inf, model, rows, by_position, requests, {EVEN: Counter()}, name)
        del model
        inf.clean()
        full = list(archived)
        for i, answer in zip(indices, updated, strict=True):
            full[i] = answer
        predictions[name] = full
    return predictions, runs, inf.peak_bytes / 2**30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--even-steps", type=int, default=0,
                        help="Training steps per Even arm, or zero to run lookup only")
    parser.add_argument("--even-mixed", action="store_true",
                        help="Run a single 50/50 replay arm in place of the original training comparison")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not directory.is_relative_to(ROOT / "experiments"):
        parser.error("Write under experiments")
    if args.even_steps < 0 or (args.even_mixed and not args.even_steps):
        parser.error("--even-steps must be nonnegative and positive with --even-mixed")
    initial = json.loads((BASELINE / "dev-report.json").read_text())
    saved = json.loads((BASELINE / "dev-predictions.json").read_text())
    baseline = saved["lookup_plus_byt5"]
    dev, test, train, _, data_files = load_data()
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in data_files}
    if hashes != initial["input_sha256"] or evaluate(dev, baseline) != initial["metrics"]["lookup_plus_byt5"]:
        raise ValueError("The frozen new_set baseline did not reproduce")
    allowed_pairs, exact, folded, _ = prepare_examples(train, count_forms(train))
    outputs, pending, _ = prepare_output(dev, exact, folded, {example.lang for example in allowed_pairs})
    if [" ".join(words) for words in outputs] != saved["improved_lookup"]:
        raise ValueError("The frozen lookup predictions did not reproduce")
    if any(len(line.split()) != len(words) for line, words in zip(baseline, outputs, strict=True)):
        raise ValueError("The frozen baseline is not aligned to transcription")

    even_path = SOURCES / "even1260a-1.2.1.zip"
    amis_path = SOURCES / "fey-amis-dictionary.zip"
    tsou_path = SOURCES / "abvd-cldf.zip"
    mukri_files = sorted(SOURCES.glob("30c19f25ec8e-ckb_mukri-ud-*.conllu"))
    for path in (even_path, amis_path, tsou_path, *mukri_files):
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    even_refs = {"official_dev": language_keys(dev, EVEN), "official_test": language_keys(test, EVEN)}
    for split in ("dev", "test"):
        path = POLYGLOSS / f"{split}-00000-of-00001.parquet"
        even_refs[f"polygloss_{split}"] = language_keys(corpus_rows(path, list(TEXT_COLUMNS)), EVEN)
    allowed_even = language_keys(train.values(), EVEN)
    even, pairs, even_stats, retained = even_data(even_path, even_refs, allowed_even)
    mukri_stats = audit_mukri(mukri_files, {"official_dev": language_keys(dev, MUKRI),
                                           "official_test": language_keys(test, MUKRI)})
    amis, tsou = amis_dictionary(amis_path), tsou_dictionary(tsou_path)
    if not all((even, amis, tsou)):
        raise ValueError("The external lexical sources must each supply entries")
    lexical, changed, sizes = lexical_arm(dev, baseline, pending, {AMIS: amis, TSOU: tsou})
    with_even, even_changed, even_sizes = lexical_arm(dev, lexical, pending, {EVEN: even})
    predictions = {"frozen_byt5": baseline, "amis_tsou_lexicons": lexical, "with_even_lexicon": with_even}
    report = {
        "scope": "development evaluation only",
        "external_even_competition_clearance": "unconfirmed",
        "overlap_policy": {"near_threshold": NEAR_THRESHOLD, "min_characters": NEAR_MIN_LENGTH},
        "input_sha256": hashes,
        "baseline_predictions_sha256": sha256(BASELINE / "dev-predictions.json"),
        "coverage": {"even": even_stats, "even_reference_counts": {k: len(v) for k, v in even_refs.items()},
                     "external_lexicon_sizes": {**sizes, **even_sizes},
                     "changed_dev_words": {**changed, **even_changed},
                     "mukri_excluded_all": mukri_stats},
    }
    directory.mkdir()
    save_json(directory / "even-training-index.json", retained)
    report["metrics"] = {name: evaluate(dev, answer) for name, answer in predictions.items()}
    save_json(directory / "dev-report.json", report)
    log(f"Audited Even: {len(retained)} sentences, {len(pairs)} training word pairs")
    if args.even_steps:
        extra, runs, peak = train_even(directory, dev, pending, baseline,
                                      [pair for pair in allowed_pairs if pair.lang == EVEN],
                                      pairs, args.even_steps, initial, mixed=args.even_mixed)
        predictions.update(extra)
        report.update(training=runs, peak_mps_driver_gib=peak)
        report["metrics"].update({name: evaluate(dev, answer) for name, answer in extra.items()})
    save_json(directory / "dev-predictions.json", {
        "rows": [{"id": row["id"], "glottocode": row["glottocode"]} for row in dev],
        "predictions": predictions,
    })
    report["dev_predictions_sha256"] = sha256(directory / "dev-predictions.json")
    save_json(directory / "dev-report.json", report)
    save_json(directory / "status.json", {"state": "completed", "split": "dev"})


if __name__ == "__main__":
    main()
