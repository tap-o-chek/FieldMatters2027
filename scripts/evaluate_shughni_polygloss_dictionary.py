"""Internal Shughni evaluation with a whole-text Pamiri holdout and a frozen model."""

import argparse
import gc
import json
import runpy
import time
from collections import Counter, defaultdict
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import EVALUATOR_FILE, ROOT
from scripts.evaluate_new_set_external import overlap, transcript_key
from scripts.evaluate_polygloss_new_set import MODEL as POLYGLOSS, REVISION as POLYGLOSS_REVISION
from scripts.evaluate_polygloss_new_set import decode, glosses_only, projected_glosses
from scripts.evaluate_shughni_lookup import Sentence, aligned_words, document_holdout, form_key
from scripts.evaluate_surprise_translation import pivot_queries, qwen_text
from scripts.existing_set_data import read_csv, sha256, text_key
from scripts.mac_decode_ablation import read_json
from scripts.rerank_qwen_mac import QWEN_REVISION
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_qwen import MODEL as QWEN, Generator
from scripts.run_surprise_glossing import SURPRISE

ARCHIVE = ROOT / "data/shughni_pamiri_online/articles.jsonl"
FILTERED = ARCHIVE.with_name("articles_without_evaluation_overlap.jsonl")
AUDIT = ROOT / "experiments/shughni-pamiri-merge-20261211.json"
PIVOT = ROOT / "experiments/surprise-translation-20261211"
SHUGHNI = "shug1248"


def corpus(dev, test):
    audit = read_json(AUDIT)
    if sha256(ARCHIVE) != audit["output_sha256"]:
        raise ValueError("Pamiri corpus differs from the deduplication audit")
    articles = [json.loads(line) for line in ARCHIVE.read_text().splitlines()]
    references = {transcript_key(row["transcription"]) for row in dev + test}
    excluded = {article["title"] for article in articles
                if any(overlap(transcript_key(row["transcription"]), references) for row in article["sentences"])}
    recorded = {article["title"] for split in audit["evaluation_transcript_overlap"].values()
                for article in split["articles"]}
    if excluded != recorded:
        raise ValueError("Whole-text exclusions no longer match the official overlap audit")
    clean = [article for article in articles if article["title"] not in excluded]
    payload = "".join(json.dumps(article, ensure_ascii=False) + "\n" for article in clean)
    if FILTERED.exists():
        if FILTERED.read_text() != payload:
            raise ValueError("Existing filtered corpus differs from the current audit")
    else:
        with FILTERED.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    entries = [(article["title"], row) for article in clean for row in article["sentences"]]
    return entries, sorted(excluded)


def dictionary(train):
    counts = defaultdict(Counter)
    aligned = 0
    for row in train:
        pairs = aligned_words(row)
        aligned += bool(pairs)
        for form, gloss in pairs:
            counts[form][gloss] += 1
    ranked = {form: sorted(choices, key=lambda g: (-choices[g], g)) for form, choices in counts.items()}
    return ranked, {"aligned_rows": aligned, "forms": len(ranked),
                    "pairs": sum(c.total() for c in counts.values()),
                    "ambiguous_forms": sum(len(choices) > 1 for choices in ranked.values())}


def pivot_available(qwen, rows):
    indices = [i for i, row in enumerate(rows) if row["translation"].strip()]
    output = list(rows)
    for i, row in zip(indices, pivot_queries(qwen, [rows[i] for i in indices]), strict=True):
        output[i] = row
    return output


def interpolate(rows, decoded, lexicon, fallback):
    predictions = {name: [] for name in ("polygloss", "word_aligned_polygloss", "dictionary", "hybrid")}
    editable = []
    coverage = Counter()
    for i, (row, generation, default) in enumerate(zip(rows, decoded, fallback, strict=True)):
        tokens = row["transcription"].split()
        positions = [j for j, token in enumerate(tokens) if text_key(token)]
        surface = [tokens[j] for j in positions]
        answer = glosses_only(generation["raw"]) if generation["completed"] else ""
        groups = gloss_string_to_word_glosses(answer)
        if not groups:
            answer = default
        if len(groups) != len(surface):
            projected = projected_glosses(tokens, generation["raw"]) if generation["completed"] else {}
            groups = [projected.get(j, tokens[j]) for j in positions]
            coverage["projection_or_copy_rows"] += 1
        predictions["polygloss"].append(answer)
        predictions["word_aligned_polygloss"].append(" ".join(groups))
        dict_result, hybrid = surface.copy(), groups.copy()
        for j, word in enumerate(surface):
            coverage["word_positions"] += 1
            if choices := lexicon.get(form_key(word)):
                coverage["covered_positions"] += 1
                dict_result[j] = hybrid[j] = choices[0]
                coverage["changed_by_dictionary"] += hybrid[j] != groups[j]
                if len(choices) > 1:
                    editable.append((i, j, surface, choices[:5], groups[j]))
        predictions["dictionary"].append(" ".join(dict_result))
        predictions["hybrid"].append(" ".join(hybrid))
    return predictions, editable, coverage


def rerank(qwen, rows, queries, hybrid, editable):
    system = ("Select the English morpheme gloss of the marked Shughni word. Use the translation and context. "
              "Choose only from the numbered glosses. Return only the option number.")
    prompts = []
    for i, j, words, choices, draft in editable:
        context = " ".join(f"<{word}>" if z == j else word for z, word in enumerate(words))
        alternatives = "\n".join(f"{rank}. {gloss}" for rank, gloss in enumerate(choices, 1))
        prompts.append(f"Shughni: {context}\nRussian: {rows[i]['translation']}\n"
                       f"English: {queries[i]['translation']}\nModel suggestion: {draft}\n{alternatives}")
    lines = qwen_text(qwen, system, prompts, 12)
    output = [answer.split() for answer in hybrid]
    stats = Counter(requested=len(editable))
    for (i, j, _, choices, _), answer in zip(editable, lines, strict=True):
        answer = answer.strip().strip(".")
        if answer in {str(n) for n in range(1, len(choices) + 1)}:
            guess = choices[int(answer) - 1]
            stats["accepted"] += 1
            stats["changed"] += guess != output[i][j]
            output[i][j] = guess
    return [" ".join(answer) for answer in output], stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, default=20)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.minutes < 1 or ROOT / "experiments" not in directory.parents or directory.exists():
        parser.error("Use a positive limit and a new experiment directory")
    started = time.monotonic()
    dev_path, test_path = SURPRISE / "dev_shughni.csv", SURPRISE / "shughni_test.csv"
    dev, test = read_csv(dev_path), read_csv(test_path)
    control = read_json(PIVOT / "dev-predictions.json")
    if [row["id"] for row in dev] != control["ids"]["shughni"]:
        raise ValueError("The official Shughni dev order changed")
    entries, excluded = corpus(dev, test)
    sentences = [Sentence(i, title, s["transcription"], s["segmentation"], s["glosses"])
                 for i, (title, s) in enumerate(entries)]
    train, holdout = document_holdout(sentences)
    held_keys = {transcript_key(row.transcription) for row in holdout}
    blocked_train = {row.document for row in train if overlap(transcript_key(row.transcription), held_keys)}
    train = [row for row in train if row.document not in blocked_train]
    held_rows = [row for row in holdout if gloss_string_to_word_glosses(row.glosses)]
    if ({row.document for row in train} & {row.document for row in holdout}
            or not held_rows or not train):
        raise ValueError("The internal split must hold out entire texts")
    internal = [{**entries[item.index][1], "id": f"pamiri_{item.index}", "language": "Shughni",
                 "glottocode": SHUGHNI, "metalanguage": "Russian"} for item in held_rows]
    lexicon, dictionary_info = dictionary(train)
    save_dir = directory
    save_dir.mkdir()
    log(f"Internal Pamiri split: {len(train)} training records, {len(held_rows)} scorable holdout records")
    qwen = Generator(args.minutes, 8)
    pivots = [{**row, "translation": t, "metalanguage": "English"} for row, t in
              zip(dev, control["pivot_translations"], strict=True)]
    internal_pivots = pivot_available(qwen, internal)
    torch = qwen.torch
    del qwen
    gc.collect()
    torch.mps.empty_cache()
    raw_dev, weight_sha, _ = decode(directory, pivots, 12, args.minutes)
    raw_holdout, _, _ = decode(directory, internal_pivots, 12, args.minutes)
    control_raw = control["predictions"]["shughni"]["polygloss"]
    dev_variants, dev_edit, dev_counts = interpolate(dev, raw_dev, lexicon, control_raw)
    if dev_variants["polygloss"] != control["predictions"]["shughni"]["english_pivot"]:
        raise ValueError("The archived English-pivot PolyGloss control did not reproduce")
    held_variants, held_edit, held_counts = interpolate(
        internal, raw_holdout, lexicon, [" ".join(row["transcription"].split()) for row in internal])
    qwen = Generator(args.minutes, 8)
    dev_variants["hybrid_qwen"], dev_rank = rerank(qwen, dev, pivots, dev_variants["hybrid"], dev_edit)
    held_variants["hybrid_qwen"], held_rank = rerank(qwen, internal, internal_pivots, held_variants["hybrid"], held_edit)
    scorer = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]
    metrics = {split: {name: scorer(answers, [row["glosses"] for row in rows]) for name, answers in variants.items()}
               for split, rows, variants in (("official_dev", dev, dev_variants), ("heldout_texts", internal, held_variants))}
    predictions = {
        "official_dev": {"rows": [r["id"] for r in dev], "predictions": dev_variants},
        "heldout_texts": {"rows": [{"id": r["id"], "article": s.document} for r, s in zip(internal, held_rows, strict=True)],
                          "predictions": held_variants},
    }
    save_json(directory / "predictions.json", predictions)
    report = {"scope": "internal evaluation", "filtered_corpus": str(FILTERED.relative_to(ROOT)),
              "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (ARCHIVE, FILTERED, dev_path, test_path, EVALUATOR_FILE)},
              "excluded_articles": excluded, "removed_train_articles_similar_to_holdout": sorted(blocked_train),
              "train_articles": sorted({r.document for r in train}), "heldout_articles": sorted({r.document for r in holdout}),
              "available_records": len(sentences), "train_records": len(train), "heldout_records": len(holdout),
              "scored_heldout_records": len(held_rows), "dictionary": dictionary_info, "metrics": metrics,
              "coverage": {"official_dev": dev_counts, "heldout_texts": held_counts},
              "reranking": {"official_dev": dev_rank, "heldout_texts": held_rank},
              "models": {"polygloss": [POLYGLOSS, POLYGLOSS_REVISION, weight_sha], "qwen": [QWEN, QWEN_REVISION]},
              "predictions_sha256": sha256(directory / "predictions.json"), "elapsed_seconds": time.monotonic() - started}
    save_json(directory / "report.json", report)
    save_json(directory / "status.json", {"state": "completed", "scope": "internal"})
    for split, variants in metrics.items():
        log(f"{split}: { {name: round(value['MER'], 6) for name, value in variants.items()} }")


if __name__ == "__main__":
    main()
