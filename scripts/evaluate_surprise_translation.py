"""Try local translation and alignment-aware editing for surprise, with a frozen control."""

import argparse
import gc
import json
import re
import runpy
import time
from collections import Counter, defaultdict
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import EVALUATOR_FILE, ROOT
from scripts.compare_existing_set_hybrids import word_positions
from scripts.evaluate_polygloss_new_set import decode, glosses_only
from scripts.existing_set_data import read_csv, sha256
from scripts.export_existing_set import template, validate_shape
from scripts.mac_decode_ablation import read_json
from scripts.rerank_qwen_mac import QWEN_REVISION
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_qwen import MODEL, Generator, parse_answer
from scripts.run_surprise_glossing import LANGUAGES, SURPRISE, key, package

CONTROL = ROOT / "experiments/surprise-sakha-shughni-20261210"
LEXICON = ROOT / "data/surprise_lexicons/yakut.jsonl"


def qwen_text(queries, system, prompts, limit):
    ids = [queries.tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": p}],
        add_generation_prompt=True, enable_thinking=False)["input_ids"] for p in prompts]
    answers = []
    with queries.torch.inference_mode():
        for start in range(0, len(ids), queries.batch_size):
            if time.monotonic() >= queries.deadline:
                raise TimeoutError("The local Qwen evaluation hit its time limit")
            encoded = queries.tokenizer.pad({"input_ids": ids[start:start + queries.batch_size]}, padding=True,
                                             return_attention_mask=True, return_tensors="pt").to("mps")
            output = queries.model.generate(**encoded, max_new_tokens=limit, do_sample=False).cpu()
            tail = output[:, encoded.input_ids.shape[1]:]
            answers.extend(t.strip() if queries.tokenizer.eos_token_id in row else ""
                           for row, t in zip(tail.tolist(), queries.tokenizer.batch_decode(tail, skip_special_tokens=True), strict=True))
            log(f"Qwen {len(answers)}/{len(ids)}")
    return answers


def pivot_queries(qwen, rows):
    translations = qwen_text(qwen, "Translate Russian into literal English. Keep the tense, number, names and repetition. Output only one line of plain English.",
                             [row["translation"] for row in rows], 160)
    return [{**row, "translation": answer, "metalanguage": "English"} if answer.isascii() and len(answer.split()) >= 1
            else row for row, answer in zip(rows, translations, strict=True)]


def edit(qwen, rows, draft):
    system = ("Edit an interlinear gloss for Shughni using its Russian translation. Work word by word, in order. "
              "Use short English meanings and standard uppercase grammatical tags, when supported. Use hyphens between "
              "morphemes and dots within a lexical gloss. Keep plausible draft analyses. Avoid guessing case or person; "
              "keep an unknown source form if needed. Output only the gloss groups separated by spaces, with no numbers.")
    words = [[word for i in word_positions(parts) if (word := parts[i])]
             for row in rows for parts in [row["transcription"].split()]]
    prompts = [f"Shughni words ({len(group)}): {' '.join(group)}\nRussian translation: {row['translation']}\n"
               f"Draft glosses, may contain mistakes: {answer}\nReturn exactly {len(group)} groups in the same order."
               for group, row, answer in zip(words, rows, draft, strict=True)]
    raw = qwen_text(qwen, system, prompts, 250)
    accepted = [len(a.split()) == len(w) and all(parse_answer(token) for token in a.split())
                for a, w in zip(raw, words, strict=True)]
    return [a if ok else fallback for a, ok, fallback in zip(raw, accepted, draft, strict=True)], sum(accepted)


def english_polygloss(directory, queries, fallback, minutes):
    output, _, _ = decode(directory, queries, 12, minutes)
    answer = [glosses_only(row["raw"]) if row["completed"] else "" for row in output]
    return [a if gloss_string_to_word_glosses(a) else b for a, b in zip(answer, fallback, strict=True)]


def read_lexicon():
    lexicon = defaultdict(set)
    if not LEXICON.is_file():
        return {}
    with LEXICON.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("lang_code") != "sah" or row.get("pos") not in ("noun", "verb", "adj", "adv", "num"):
                continue
            meanings = {gloss.casefold().removeprefix("to ").removeprefix("a ").removeprefix("an ")
                        for sense in row.get("senses", []) if not (sense.get("alt_of") or sense.get("form_of"))
                        for gloss in sense.get("glosses", [])}
            if len(meanings) == 1:
                meaning = next(iter(meanings))
                if re.fullmatch(r"[a-z]+(?: [a-z]+)?", meaning):
                    lexicon[key(row["word"])].add(meaning.replace(" ", "."))
    return {form: next(iter(choices)) for form, choices in lexicon.items() if form and len(choices) == 1}


def lexical_edit(rows, draft, dictionary, *, aggressive):
    answers = []
    for row, original in zip(rows, draft, strict=True):
        words = row["transcription"].split()
        words = [words[i] for i in word_positions(words)]
        groups = gloss_string_to_word_glosses(original)
        if len(words) != len(groups):
            answers.append(original)
            continue
        updated = []
        for word, group in zip(words, groups, strict=True):
            root, sep, tail = group.partition("-")
            suggestion = dictionary.get(key(word))
            if suggestion and (key(word) == key(root) or (aggressive and re.fullmatch(r"[a-z.]+", root))):
                group = suggestion + sep + tail
            updated.append(group)
        answers.append(" ".join(updated) if updated != groups else original)
    return answers


def select(scorer, rows, variants):
    gold = [row["glosses"] for row in rows]
    scores = {name: scorer(lines, gold) for name, lines in variants.items()}
    per_row = {name: [scorer([a], [b])["MER"] for a, b in zip(lines, gold, strict=True)]
               for name, lines in variants.items()}
    candidates = [name for name in variants if scores[name]["MER"] < scores["polygloss"]["MER"]
                  and all(a <= b + 1e-9 for a, b in zip(per_row[name], per_row["polygloss"], strict=True))]
    return min(candidates, key=lambda k: scores[k]["MER"], default="polygloss"), scores, per_row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, default=20)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.minutes < 1 or ROOT / "experiments" not in directory.parents or directory.exists():
        parser.error("Use a positive limit and a new directory under experiments")
    prior = read_json(CONTROL / "report.json")
    paths = {lang: (SURPRISE / f"dev_{lang}.csv", SURPRISE / f"{lang}_test.csv") for lang in LANGUAGES}
    hashes = {str(p.relative_to(ROOT)): sha256(p) for pair in paths.values() for p in pair}
    if any(prior["official_input_sha256"][name] != digest for name, digest in hashes.items()):
        raise ValueError("The surprise templates changed")
    dev = {lang: read_csv(pair[0]) for lang, pair in paths.items()}
    test = {lang: read_csv(pair[1]) for lang, pair in paths.items()}
    raw = read_json(CONTROL / "dev-predictions.json")
    controls = {lang: [r["polygloss"] for r in raw[2*i:2*i+2]] for i, lang in enumerate(LANGUAGES)}
    versions = {lang: {"polygloss": controls[lang]} for lang in LANGUAGES}
    directory.mkdir()
    scorer = runpy.run_path(EVALUATOR_FILE)["evaluate_gloss_list"]
    for lang in LANGUAGES:
        if scorer(controls[lang], [r["glosses"] for r in dev[lang]]) != prior["dev_metrics"][lang]["polygloss"]:
            raise ValueError("The frozen PolyGloss control differs from the official dev score")
    dictionary = read_lexicon()
    for name, aggressive in (("dictionary_copy", False), ("dictionary_root", True)):
        versions["sakha"][name] = lexical_edit(dev["sakha"], controls["sakha"], dictionary, aggressive=aggressive)
    qwen = Generator(args.minutes, 6)
    pivot = pivot_queries(qwen, dev["shughni"])
    versions["shughni"]["qwen_edit"], accepted = edit(qwen, dev["shughni"], controls["shughni"])
    torch = qwen.torch
    del qwen
    gc.collect()
    torch.mps.empty_cache()
    versions["shughni"]["english_pivot"] = english_polygloss(directory, pivot, controls["shughni"], args.minutes)
    picked, metrics, row_mer = {}, {}, {}
    for lang in LANGUAGES:
        picked[lang], metrics[lang], row_mer[lang] = select(scorer, dev[lang], versions[lang])
    save_json(directory / "dev-predictions.json", {"ids": {l:[r["id"] for r in rows] for l,rows in dev.items()},
                                                   "predictions": versions, "pivot_translations": [r["translation"] for r in pivot]})
    report = {"metrics": metrics, "row_mer": row_mer, "selected": picked, "qwen": [MODEL,QWEN_REVISION],
              "sakha_dictionary_entries": len(dictionary), "qwen_edit_dev_accepted": accepted,
              "input_sha256": hashes, "evaluator_sha256": sha256(EVALUATOR_FILE),
              "dictionary_sha256": sha256(LEXICON) if dictionary else None}
    save_json(directory / "report.json", report)
    log(f"Selected {picked}")
    if any(name != "polygloss" for name in picked.values()):
        final = {}
        for lang, path in paths.items():
            _, _, fields, reference = template(path[1])
            source = CONTROL / f"{lang}_predictions.csv"
            lines = read_csv(source)
            validate_shape(fields, reference, list(lines[0]), lines)
            if reference != test[lang]:
                raise ValueError("Unexpected surprise test row order")
            final[lang] = [line["glosses"] for line in lines]
        if picked["sakha"] != "polygloss":
            final["sakha"] = lexical_edit(test["sakha"], final["sakha"], dictionary,
                                         aggressive=picked["sakha"] == "dictionary_root")
        if picked["shughni"] != "polygloss":
            qwen = Generator(args.minutes, 6)
            if picked["shughni"] == "qwen_edit":
                final["shughni"], report["qwen_edit_test_accepted"] = edit(qwen, test["shughni"], final["shughni"])
                del qwen
            else:
                pivot = pivot_queries(qwen, test["shughni"])
                del qwen
                gc.collect()
                torch.mps.empty_cache()
                final["shughni"] = english_polygloss(directory, pivot, final["shughni"], args.minutes)
        outputs = {lang: [{"selected": answer} for answer in answers] for lang, answers in final.items()}
        report["output_sha256"] = package(directory, test, outputs, dict.fromkeys(LANGUAGES, "selected"), hashes)
        save_json(directory / "report.json", report)
    save_json(directory / "status.json", {"state": "completed", "zip_exported": "output_sha256" in report})


if __name__ == "__main__":
    main()
