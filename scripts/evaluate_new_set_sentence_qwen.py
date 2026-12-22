"""Test sentence-level Qwen glossing for the four low-resource new_set languages."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import ROOT, count_forms, load_data
from scripts.compare_existing_set_hybrids import accent_key
from scripts.evaluate_new_set_japhug_sentence import BASELINE, EXPORT, JAPHUG
from scripts.evaluate_surprise_translation import qwen_text
from scripts.existing_set_data import read_csv, sha256, text_key
from scripts.mac_decode_ablation import read_json
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import aligned_groups, prepare_examples
from scripts.run_new_set_joint import clean_train
from scripts.run_new_set_qwen import Generator, evaluate, form_key, package_predictions

SYSTEM = (
    "You write interlinear morpheme glosses, one English lexical gloss or grammatical "
    "gloss group per numbered source word. Use capitals for grammar, dots inside a label "
    "and hyphens or equals between morphemes. Follow the demonstrated conventions. "
    "Use the translation to resolve meanings. Return just the groups in the same source "
    "order separated by |. Every group must be a single token, with no whitespace. "
    "Keep the source word only if no plausible analysis is available."
)


def lexical_words(row):
    return [(i, word) for i, word in enumerate(row["transcription"].split()) if text_key(word)]


def annotated(train):
    result = defaultdict(list)
    for row in train.values():
        words = lexical_words(row)
        aligned = aligned_groups(row)
        if not words or any(i not in aligned or "|" in aligned[i] for i, _ in words):
            continue
        if max(len(row["transcription"].encode()), len(row["glosses"].encode())) > 320:
            continue
        result[row["glottocode"]].append((
            {form_key(word) for _, word in words}, " ".join(word for _, word in words),
            row["translation"] or "", " | ".join(aligned[i] for i, _ in words),
        ))
    return result


def query(row, train_examples, exact, folded):
    words = lexical_words(row)
    forms = {form_key(w) for _, w in words}
    samples = sorted(train_examples, key=lambda item: (-len(forms & item[0]), len(item[0]), item[1]))[:3]
    demonstrations = "\n\n".join(f"Example source: {source}\nTranslation: {translation}\nGlosses: {glosses}"
                                   for _, source, translation, glosses in samples)
    vocabulary = []
    for j, (_, word) in enumerate(words, 1):
        gloss = exact.get(form_key(word)) or folded.get(accent_key(word))
        if gloss:
            vocabulary.append(f"{j}={gloss}")
    numbered = " ".join(f"{i}. {word}" for i, (_, word) in enumerate(words, 1))
    return (f"Language: {row['language']}\n{demonstrations}\n\nSource words: {numbered}\n"
            f"Translation ({row['metalanguage']}): {row['translation']}\n"
            f"Gloss hints for numbered words: {'; '.join(vocabulary)}\n"
            f"Return exactly {len(words)} groups separated by |.")


def parse(answer, count):
    answer = re.sub(r"^\s*(?:gloss(?:es)?\s*:\s*)", "", answer.strip(), flags=re.IGNORECASE)
    parts = [token.strip().strip("`") for token in answer.strip().strip("|").split("|")]
    if len(parts) != count or any(not part or any(c.isspace() for c in part) or
                                  gloss_string_to_word_glosses(part) != [part] for part in parts):
        return None
    return parts


def infer(generator, rows, old, examples, exact, folded):
    prompts = [query(row, examples[row["glottocode"]], exact[row["glottocode"]], folded[row["glottocode"]])
               for row in rows]
    outputs = qwen_text(generator, SYSTEM, prompts, 256)
    variants = {"qwen_sentence": [], "qwen_oov": []}
    coverage = Counter()
    for row, baseline, answer in zip(rows, old, outputs, strict=True):
        lang = row["glottocode"]
        words = lexical_words(row)
        parts = parse(answer, len(words))
        groups = baseline.split()
        if len(groups) != len(row["transcription"].split()):
            raise ValueError(f"Baseline is not aligned on {row['id']}")
        merged, hybrid = groups.copy(), groups.copy()
        if parts:
            coverage[lang] += 1
            for (i, word), gloss in zip(words, parts, strict=True):
                merged[i] = gloss
                if form_key(word) not in exact[lang] and accent_key(word) not in folded[lang]:
                    hybrid[i] = gloss
        variants["qwen_sentence"].append(" ".join(merged))
        variants["qwen_oov"].append(" ".join(hybrid))
    return variants, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--japhug", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.exists() or ROOT / "experiments" not in directory.parents:
        parser.error("Use a new directory under experiments")
    dev, test, train, _, files = load_data()
    manifest = read_json(EXPORT / "manifest.json")
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in files}
    if any(manifest["input_sha256"].get(name) != digest for name, digest in hashes.items()):
        raise ValueError("Changed new_set inputs")
    train, exclusions = clean_train(train, dev, test)
    if exclusions != read_json(BASELINE / "exclusions.json"):
        raise ValueError("Train exclusions changed")
    _, exact, folded, _ = prepare_examples(train, count_forms(train))
    examples = annotated(train)
    prior = read_json(BASELINE / "dev-predictions.json")
    if prior["rows"] != [{k: row[k] for k in ("id", "glottocode")} for row in dev]:
        raise ValueError("Dev rows changed")
    current = prior["predictions"]["clean_balanced"].copy()
    for i, row in enumerate(dev):
        if row["glottocode"] == "mukr1239":
            current[i] = prior["predictions"]["clean_adapted"][i]
    dev_indices = [i for i, row in enumerate(dev) if row["glottocode"] != JAPHUG]
    rows = [dev[i] for i in dev_indices]
    fallback = [current[i] for i in dev_indices]
    directory.mkdir()
    generator = Generator(25, 6)
    variants, covered = infer(generator, rows, fallback, examples, exact, folded)
    all_variants = {"baseline": fallback, **variants}
    languages = tuple(sorted({row["glottocode"] for row in rows}))
    scores = {name: evaluate(rows, lines, languages=languages) for name, lines in all_variants.items()}
    policies = {}
    for lang, baseline in scores["baseline"]["languages"].items():
        candidates = [name for name in variants if scores[name]["languages"][lang]["MER"] <= baseline["MER"] - .01]
        policies[lang] = min(candidates, key=lambda name: scores[name]["languages"][lang]["MER"], default="baseline")
    best = [all_variants[policies[row["glottocode"]]][i] for i, row in enumerate(rows)]
    full_dev = current.copy()
    for i, gloss in zip(dev_indices, best, strict=True):
        full_dev[i] = gloss
    japhug_report = None
    if args.japhug is not None:
        japhug_report = read_json(args.japhug / "report.json")
        if japhug_report.get("package"):
            selected = japhug_report["selected"]
            saved_dev = args.japhug / "dev-predictions.json"
            if sha256(saved_dev) != japhug_report["dev_predictions_sha256"]:
                raise ValueError("Japhug dev predictions changed")
            japhug_dev = read_json(saved_dev)
            indices = [i for i, row in enumerate(dev) if row["glottocode"] == JAPHUG]
            if [dev[i]["id"] for i in indices] != japhug_dev["ids"]:
                raise ValueError("Japhug dev rows are misaligned")
            for i, gloss in zip(indices, japhug_dev["predictions"][selected], strict=True):
                full_dev[i] = gloss
    report = {"input_sha256": hashes, "dev_scores": scores, "policies": policies, "dev_accepted": covered,
              "full_dev_before": evaluate(dev, current), "full_dev_after": evaluate(dev, full_dev)}
    strict = read_json(BASELINE / "report.json")["subsets"]["stricter_57"]
    strict_rows = [dev[i] for i in strict]
    report["strict_dev"] = {
        "ids": [row["id"] for row in strict_rows],
        "before": evaluate(strict_rows, [current[i] for i in strict]),
        "after": evaluate(strict_rows, [full_dev[i] for i in strict]),
    }
    log(f"New-set sentence Qwen {policies}; macro MER {report['full_dev_before']['macro_mer']:.6f} -> {report['full_dev_after']['macro_mer']:.6f}")
    save_json(directory / "dev-predictions.json", {"ids": [r["id"] for r in rows], "predictions": all_variants})
    if any(name != "baseline" for name in policies.values()):
        source = EXPORT / "predictions.csv"
        expected_sha = manifest["files_sha256"][source.name]
        if japhug_report and japhug_report.get("package"):
            source = args.japhug / "predictions.csv"
            expected_sha = japhug_report["package"][source.name]
        if sha256(source) != expected_sha:
            raise ValueError("Test baseline predictions changed")
        reference = read_csv(source)
        if [r["id"] for r in reference] != [r["id"] for r in test]:
            raise ValueError("Test IDs changed")
        positions = [i for i, row in enumerate(test) if policies.get(row["glottocode"], "baseline") != "baseline"]
        test_rows = [test[i] for i in positions]
        outputs = [row["glosses"] for row in reference]
        generated, accepted = infer(generator, test_rows, [outputs[i] for i in positions], examples, exact, folded)
        for j, (i, row) in enumerate(zip(positions, test_rows, strict=True)):
            outputs[i] = generated[policies[row["glottocode"]]][j]
        report["package"] = package_predictions(directory, test, outputs)
        report["test_accepted"] = accepted
        report["test_baseline_sha256"] = expected_sha
    save_json(directory / "report.json", report)
    save_json(directory / "status.json", {"state": "completed", "zip_exported": "package" in report})


if __name__ == "__main__":
    main()
