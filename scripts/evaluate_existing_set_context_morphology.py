"""Evaluate conservative context and morphological corrections on the existing ensemble."""

import argparse
import csv
import re
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from glossing.igt import gloss_string_to_word_glosses

from scripts.adapt_word_existing_set import expanded_words
from scripts.compare_sigmorphon_2023 import recover_forms
from scripts.evaluate_gitksan_morphology import lexicon, proposals, surface_key
from scripts.evaluate_glosslm_dev import existing_control
from scripts.evaluate_new_set_external import overlap, transcript_key
from scripts.existing_set_data import LANGUAGES, corpus_rows, evaluate, sha256, text_key
from scripts.export_existing_set import template, validate_shape, write_csv
from scripts.mac_decode_ablation import ROOT, form_key, read_json
from scripts.run_existing_set import save_json

INCUMBENT = ROOT / "experiments/existing-set-combined-20261210"
MORPHEME_BOUNDARY = re.compile(r"([-=])")
TRANSLATION_WORD = re.compile(r"[^\W\d_]+")


def translation_words(row):
    return {token for token in TRANSLATION_WORD.findall((row.get("translation") or "").casefold())
            if len(token) >= 4}


def context_features(words, position):
    return [(offset, text_key(words[position + offset])) for offset in (-2, -1, 1, 2)
            if 0 <= position + offset < len(words) and text_key(words[position + offset])]


def collect(data, test):
    allowed = set()
    for item in data.target:
        source, _, translation = item.prompt.removeprefix(f"gloss {item.lang}: ").partition("\ntranslation: ")
        allowed.add((item.lang, source.strip(), item.target, translation.strip()))
    references = defaultdict(set)
    for row in data.dev + test:
        references[row["glottocode"]].add(transcript_key(row["transcription"]))
    morphology, approved = defaultdict(list), []
    frequency, filtered = defaultdict(Counter), Counter()
    path = ROOT / data.manifest["train"]["path"]
    for row in corpus_rows(path, ["glottocode", "transcription", "glosses", "segmentation", "translation"]):
        lang = row["glottocode"]
        source, gloss, translation = ((row[k] or "").strip() for k in ("transcription", "glosses", "translation"))
        identity = lang, source, gloss, translation
        if identity not in allowed:
            continue
        allowed.remove(identity)
        if overlap(transcript_key(source), references[lang]):
            filtered[lang] += 1
            continue
        words = [word for word in source.split() if text_key(word)]
        gold = gloss_string_to_word_glosses(gloss)
        segments = [word for word in (row["segmentation"] or "").split() if text_key(word)]
        if len(words) != len(gold):
            continue
        if len(words) == len(source.split()) or (
            len(segments) == len(words)
            and all(text_key(word) == text_key(segment) for word, segment in zip(words, segments, strict=True))
        ):
            approved.append((lang, words, gold, translation_words(row)))
            for word, group in zip(words, gold, strict=True):
                frequency[lang, form_key(word)][group] += 1
        if len(words) != len(segments):
            continue
        for word, segment, labels in zip(words, segments, gold, strict=True):
            pieces = tuple(surface_key(piece) for piece in MORPHEME_BOUNDARY.split(segment)[::2])
            split = MORPHEME_BOUNDARY.split(labels)
            if len(pieces) == len(split[::2]) <= 5 and all(pieces) and all(split[::2]) \
                    and "".join(pieces) == surface_key(word):
                morphology[lang].append((pieces, tuple(split[::2]), tuple(split[1::2])))
    if allowed:
        raise ValueError(f"{len(allowed)} audited rows were not found in the training corpus")
    contexts = defaultdict(Counter)
    for lang, words, gold, translation in approved:
        for position, (word, group) in enumerate(zip(words, gold, strict=True)):
            form = (lang, form_key(word))
            if len(frequency[form]) < 2:
                continue
            for feature in [*context_features(words, position), *((0, w) for w in translation)]:
                contexts[form, feature][group] += 1
    models = {}
    for lang in LANGUAGES:
        stems, suffixes, patterns = lexicon(morphology[lang])
        models[lang] = (stems, suffixes, {pattern: count for pattern, count in patterns.items() if count >= 2})
    return models, contexts, frequency, {"near_filter": filtered, "aligned_words": {
        lang: len(pairs) for lang, pairs in morphology.items()}}


def alternatives(data, model, contexts, frequency):
    _, first, _ = expanded_words(data)
    recovered, _ = recover_forms(data)
    approximate = defaultdict(set)

    def deletions(word):
        return {word, *(word[:i] + word[i + 1:] for i in range(len(word)))}

    for lang, word in frequency:
        if len(word) >= 4:
            for code in deletions(word):
                approximate[lang, code].add(word)

    @lru_cache(maxsize=16384)
    def nearest(lang, word):
        if len(word) < 5 or (lang, word) in frequency:
            return None
        neighbors = {other for code in deletions(word) for other in approximate.get((lang, code), ())}
        # A shared deletion also captures substitutions. Test insertions/deletions
        # directly so that a two-edit rearrangement cannot join the same candidate set.
        evidence = Counter()
        for other in neighbors:
            if len(other) == len(word):
                close = sum(a != b for a, b in zip(other, word, strict=True)) == 1
            else:
                close = abs(len(other) - len(word)) == 1 and (word in deletions(other) or other in deletions(word))
            if close:
                evidence.update(frequency[lang, other])
        return next(iter(evidence)) if len(evidence) == 1 and evidence.total() >= 2 else None

    @lru_cache(maxsize=16384)
    def morphology(lang, word):
        if len(word) > 28:
            return None
        options = proposals(word, *model[lang])
        return options[0].gloss if len(options) == 1 else None

    def predict(row, baseline):
        lang = row["glottocode"]
        words, incumbent = row["transcription"].split(), baseline.split()
        if len(words) != len(incumbent):
            raise ValueError(f"The baseline did not align for {row['id']}")
        morph, syntax, semantic, similar = (incumbent.copy() for _ in range(4))
        translation = translation_words(row)
        for i, (word, old) in enumerate(zip(words, incumbent, strict=True)):
            if not text_key(word):
                continue
            key = (lang, form_key(word))
            if key[1] not in data.lexicon[lang] and key not in first and key not in recovered:
                if suggestion := morphology(lang, word):
                    morph[i] = suggestion
                if suggestion := nearest(lang, key[1]):
                    similar[i] = suggestion
            counts = frequency.get(key, {})
            if old not in counts or len(counts) < 2:
                continue
            context = context_features(words, i)
            syntactic = set()
            semantic_support = set()
            for feature in [*context, *((0, w) for w in translation)]:
                # Require pure evidence in several training occurrences.
                signal = contexts.get((key, feature))
                if signal and len(signal) == 1 and signal.total() >= 3:
                    result = next(iter(signal))
                    if feature[0] in (-1, 1):
                        syntactic.add(result)
                    elif feature[0] == 0:
                        semantic_support.add(result)
            if len(syntactic) == 1:
                syntax[i] = next(iter(syntactic))
            candidates = {label for label, count in counts.items() if count >= 2 and any(
                part.islower() and part in translation for part in TRANSLATION_WORD.findall(label)
            )}
            union = semantic_support | candidates
            if len(union) == 1:
                semantic[i] = next(iter(union))
        merged = [guessed if guessed != old else similar[i] for i, (guessed, old) in
                  enumerate(zip(morph, incumbent, strict=True))]
        return dict(zip(("morphology", "neighbor", "translation", "near_form", "morphology_then_near"),
                        map(" ".join, (morph, syntax, semantic, similar, merged)), strict=True))
    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.exists() or ROOT / "experiments" not in directory.parents:
        parser.error("Use a new directory under experiments")
    data, baseline = existing_control()
    source = ROOT / data.manifest["official_test"]["path"]
    encoding, newline, fields, test = template(source)
    models, contexts, frequency, train = collect(data, test)
    predict = alternatives(data, models, contexts, frequency)
    variants = [predict(row, old) for row, old in zip(data.dev, baseline, strict=True)]
    names = tuple(variants[0])
    answers = {"baseline": baseline, **{name: [row[name] for row in variants] for name in names}}
    full = {name: evaluate(data, predictions) for name, predictions in answers.items()}
    subsets = []
    for part in (0, 1):
        seen = Counter()
        ids = []
        for i, row in enumerate(data.dev):
            lang = row["glottocode"]
            if seen[lang] % 2 == part:
                ids.append(i)
            seen[lang] += 1
        split = replace(data, dev=[data.dev[i] for i in ids])
        subsets.append({name: evaluate(split, [predictions[i] for i in ids]) for name, predictions in answers.items()})
    selected = {}
    for lang in LANGUAGES:
        possible = [name for name in names if full[name]["languages"][lang]["MER"] < full["baseline"]["languages"][lang]["MER"]
                    and all(split[name]["languages"][lang]["MER"] <= split["baseline"]["languages"][lang]["MER"]
                            for split in subsets)]
        selected[lang] = min(possible, key=lambda name: full[name]["languages"][lang]["MER"], default="baseline")
    final = [answers[selected[row["glottocode"]]][i] for i, row in enumerate(data.dev)]
    full["selected"] = evaluate(data, final)
    directory.mkdir()
    save_json(directory / "dev-predictions.json", {"ids": [row["id"] for row in data.dev], **answers, "selected": final})
    report = {"train": train, "selected": selected, "metrics": full, "split_half_metrics": subsets,
              "dev_predictions_sha256": sha256(directory / "dev-predictions.json")}
    if full["selected"]["macro_mer"] < full["baseline"]["macro_mer"]:
        reference = read_json(INCUMBENT / "manifest.json")
        csv_path = INCUMBENT / "predictions.csv"
        if sha256(csv_path) != reference["output_sha256"][csv_path.name]:
            raise ValueError("The previous export differs from its manifest")
        with csv_path.open(encoding=encoding, newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            incumbent = list(reader)
        validate_shape(fields, test, reader.fieldnames, incumbent)
        output = []
        for row, old in zip(test, incumbent, strict=True):
            name = selected[row["glottocode"]]
            output.append(old["glosses"] if name == "baseline" else predict(row, old["glosses"])[name])
        result = directory / "predictions.csv"
        write_csv(result, encoding, newline, fields, test, output)
        archive = directory / "existing_set_submission.zip"
        payload = result.read_bytes()
        with ZipFile(archive, "x", compression=ZIP_DEFLATED) as stream:
            stream.writestr(ZipInfo(result.name), payload, compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as stream:
            if stream.testzip() is not None or stream.namelist() != [result.name] or stream.read(result.name) != payload:
                raise ValueError("ZIP failed verification")
        report["package"] = {"output_sha256": {path.name: sha256(path) for path in (result, archive)},
                             "test_rows": len(test), "changed_rows": sum(
                                 row["glosses"] != line for row, line in zip(incumbent, output, strict=True))}
    save_json(directory / "report.json", report)
    print(selected, {name: round(result["macro_mer"], 6) for name, result in full.items()}, flush=True)


if __name__ == "__main__":
    main()
