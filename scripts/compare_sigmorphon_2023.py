"""Compare the archived existing_set system with the 2023 word scoring convention."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.adapt_word_existing_set import expanded_words
from scripts.compare_byt5_mac import ROOT, metrics
from scripts.existing_set_data import corpus_rows, sha256, text_key
from scripts.mac_decode_ablation import REFINEMENT, aligned_glosses, form_key, load_dev
from scripts.refine_existing_set import project
from scripts.run_existing_set import save_json

HISTORICAL_LANGUAGES = ("gitx1241", "lezg1247", "natu1246", "nyan1302")
ZERO_SEGMENTS = {"0", "Ø", "∅"}
MIN_SUPPORT = 2


def historical_word_accuracy(rows, predictions):
    # The published scorer uses whitespace tokens and counts missing predictions as errors.
    totals, correct = Counter(), Counter()
    for row, prediction in zip(rows, predictions, strict=True):
        lang = row["glottocode"]
        if lang not in HISTORICAL_LANGUAGES:
            continue
        gold = row["glosses"].split()
        totals[lang] += len(gold)
        correct[lang] += sum(p == g and p != "[UNK]" for p, g in zip(prediction.split(), gold))
    return {"languages": {lang: {"correct": correct[lang], "total": totals[lang],
                                 "accuracy": correct[lang] / totals[lang]} for lang in HISTORICAL_LANGUAGES},
            "micro": correct.total() / totals.total()}


def segment_keys(group):
    without_zero = "".join(part for part in re.split(r"[-=]", group) if part not in ZERO_SEGMENTS)
    return text_key(group), text_key(without_zero)


def recover_forms(data):
    unmatched = set()
    for example in data.target:
        source = example.prompt.removeprefix(f"gloss {example.lang}: ").partition("\ntranslation: ")[0]
        if len(source.split()) != len(example.target.split()):
            unmatched.add((example.lang, source, example.target))

    train_path = ROOT / data.manifest["train"]["path"]
    columns = ["glottocode", "transcription", "glosses", "segmentation"]
    recovered = defaultdict(set)
    for row in corpus_rows(train_path, columns):
        lang, source, gold = row["glottocode"], (row["transcription"] or "").strip(), (row["glosses"] or "").strip()
        if (lang, source, gold) not in unmatched or not row["segmentation"]:
            continue
        words = [word for word in source.split() if text_key(word)]
        segments = [segment for segment in row["segmentation"].split() if text_key(segment)]
        glosses = gloss_string_to_word_glosses(gold)
        if len(words) != len(segments) or len(words) != len(glosses):
            continue
        if all(text_key(word) in segment_keys(segment) for word, segment in zip(words, segments, strict=True)):
            recovered[(lang, source, gold)].add(tuple(zip(map(form_key, words), glosses, strict=True)))

    supports = defaultdict(Counter)
    row_counts = Counter()
    for (lang, _, _), alignments in recovered.items():
        if len(alignments) != 1:
            continue
        row_counts[lang] += 1
        for word, gloss in set(next(iter(alignments))):
            supports[(lang, word)][gloss] += 1
    additions = {key: next(iter(options)) for key, options in supports.items()
                 if len(options) == 1 and options.total() >= MIN_SUPPORT and key[1] not in data.lexicon[key[0]]}
    return additions, row_counts


def collect():
    data, fixed, unknown, baseline, pools, current, _ = load_dev()
    positions = [entry[1] for entry in unknown]
    comparison = historical_word_accuracy(data.dev, project(fixed, positions, baseline))
    _, prior_additions, _ = expanded_words(data)
    additions, recovered_rows = recover_forms(data)
    trial, edits = [], Counter()
    for (_, (row, _), form, _), old in zip(unknown, baseline, strict=True):
        lang = data.dev[row]["glottocode"]
        key = lang, form_key(form)
        revised = additions.get(key, old)
        if revised != old:
            edits[lang] += 1
        trial.append(revised)

    gitksan = Counter()
    for index, lang, gold in aligned_glosses(data, unknown):
        if lang == "gitx1241":
            gitksan["scorable"] += 1
            gitksan["correct"] += gloss_string_to_word_glosses(baseline[index]) == gold
            gitksan["gold_in_incumbent_pool"] += any(gloss_string_to_word_glosses(guess) == gold for guess in pools[index])
    return {"scope": "official existing_set dev only", "rows": len(data.dev),
            "source_predictions_sha256": sha256(REFINEMENT / "dev-word-choices.json"),
            "input_sha256": {key: data.manifest[key]["sha256"] for key in
                             ("official_dev", "official_test", "evaluator", "train", "dev", "test")},
            "historical_word_convention": comparison, "current": current, "gitksan_oov": gitksan,
            "segmentation_recovery": {"min_support_sentences": MIN_SUPPORT, "recovered_train_rows": recovered_rows,
                                      "new_forms": Counter(lang for lang, word in additions if (lang, word) not in prior_additions),
                                      "switched_dev_positions": edits, "metrics": metrics(data, fixed, unknown, trial)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    destination = args.report.resolve()
    if destination.exists() or destination.suffix != ".json" or not destination.is_relative_to(ROOT / "experiments"):
        parser.error("Use a new JSON path under experiments")
    save_json(destination, collect())


if __name__ == "__main__":
    main()
