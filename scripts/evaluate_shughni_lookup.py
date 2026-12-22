"""Evaluate a word-form dictionary on a document holdout from the audited Pamiri export."""

import argparse
import json
import random
import re
import runpy
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import EVALUATOR_FILE, ROOT
from scripts.existing_set_data import sha256, text_key

AUDIT = ROOT / "experiments/shughni-pamiri-audit-20261209.json"
RECORD_BOUNDARY = re.compile(r"\n(?=[^\n\t]*\t\[title_en:)")
EDGE_PUNCTUATION = ',.!?;:…«»“”„"()[]{}'
SEED = 2027
HOLDOUT_FRACTION = 0.20


@dataclass(frozen=True)
class Sentence:
    index: int
    document: str
    transcription: str
    segmentation: str
    glosses: str


def read_export():
    audit = json.loads(AUDIT.read_text())
    name, info = max(audit["input_files"].items(), key=lambda entry: entry[1]["records"])
    path = ROOT / name
    if sha256(path) != info["sha256"]:
        raise ValueError("The latest Pamiri export differs from the audited file")

    rows = []
    records = RECORD_BOUNDARY.split(path.read_text(encoding="utf-8-sig").rstrip("\n"))
    for index, record in enumerate(records, 1):
        fields = record.split("\t")
        offsets = [i for i, field in enumerate(fields) if "{{" in field]
        payloads = {tuple(field.strip() for field in fields[start:end])
                    for start, end in zip(offsets, (offsets + [len(fields)])[1:], strict=True)}
        if len(payloads) != 1 or len(payload := payloads.pop()) not in (3, 4):
            raise ValueError(f"Unrecognized or conflicting payload in record {index}")
        source, *_, segmentation, glosses = payload
        title = " ".join(unicodedata.normalize("NFC", fields[0]).casefold().split())
        rows.append(Sentence(index, title, source.replace("{{", "").replace("}}", ""), segmentation, glosses))

    if len(rows) != info["records"] or len({text_key(row.transcription) for row in rows}) != len(rows):
        raise ValueError("The audit and the reconstructed corpus have different unique records")
    if len({row.document for row in rows}) != audit["counts"]["source_text_titles"]:
        raise ValueError("The number of corpus text titles changed")
    return rows, name, info["sha256"]


def document_holdout(rows):
    documents = sorted({row.document for row in rows})
    held_out = set(random.Random(SEED).sample(documents, round(HOLDOUT_FRACTION * len(documents))))
    train = [row for row in rows if row.document not in held_out]
    evaluation = [row for row in rows if row.document in held_out]
    return train, evaluation


def form_key(word):
    return unicodedata.normalize("NFC", word.strip(EDGE_PUNCTUATION)).casefold()


def aligned_words(row):
    source = [form_key(word) for word in row.transcription.split() if text_key(word)]
    segments = [text_key(word) for word in row.segmentation.split() if text_key(word)]
    glosses = gloss_string_to_word_glosses(row.glosses)
    if len(segments) == len(glosses) and segments == [text_key(form) for form in source]:
        return list(zip(source, glosses, strict=True))
    return []


def make_dictionary(train):
    gloss_counts = defaultdict(Counter)
    aligned_rows = training_pairs = 0
    for row in train:
        pairs = aligned_words(row)
        aligned_rows += bool(pairs)
        training_pairs += len(pairs)
        for form, gloss in pairs:
            gloss_counts[form][gloss] += 1
    dictionary = {form: min(counts, key=lambda gloss: (-counts[gloss], gloss))
                  for form, counts in gloss_counts.items()}
    return dictionary, {"aligned_train_rows": aligned_rows, "training_pairs": training_pairs,
                        "forms": len(dictionary), "ambiguous_forms": sum(len(x) > 1 for x in gloss_counts.values())}


def evaluate(rows, dictionary):
    scorer = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]
    predictions = {"copy_source": [], "dictionary": []}
    covered = total = 0
    for row in rows:
        words = row.transcription.split()
        forms = [form_key(word) for word in words if text_key(word)]
        total += len(forms)
        covered += sum(form in dictionary for form in forms)
        predictions["copy_source"].append(" ".join(words))
        predictions["dictionary"].append(" ".join(dictionary.get(form_key(word), word) for word in words))

    references = [row.glosses for row in rows]
    results = {}
    for name, lines in predictions.items():
        scores = scorer(lines, references)
        results[name] = {key: value["micro"] if isinstance(value, dict) else value for key, value in scores.items()}
    return results, {"covered_word_positions": covered, "word_positions": total, "coverage": covered / total}


def split_summary(rows):
    return {"documents": len({row.document for row in rows}), "records": [row.index for row in rows],
            "rows": len(rows), "scorable": sum(bool(gloss_string_to_word_glosses(row.glosses)) for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="New JSON path under experiments")
    args = parser.parse_args()
    output = args.report.resolve()
    if output.suffix != ".json" or not output.is_relative_to(ROOT / "experiments"):
        parser.error("Use a new .json path under experiments")

    rows, source, digest = read_export()
    train, holdout = document_holdout(rows)
    if {row.document for row in train} & {row.document for row in holdout}:
        raise ValueError("A source text appears in both partitions")
    scorable = [row for row in holdout if gloss_string_to_word_glosses(row.glosses)]
    dictionary, dictionary_stats = make_dictionary(train)
    metrics, coverage = evaluate(scorable, dictionary)
    report = {
        "scope": "internal Pamiri Online document holdout",
        "source": source, "source_sha256": digest, "audit_sha256": sha256(AUDIT),
        "evaluator": str(EVALUATOR_FILE.relative_to(ROOT)), "evaluator_sha256": sha256(EVALUATOR_FILE),
        "glossing_version": version("glossing"),
        "split": {"seed": SEED, "held_out_fraction_of_documents": HOLDOUT_FRACTION,
                  "train": split_summary(train), "holdout": split_summary(holdout),
                  "scored_records": [row.index for row in scorable]},
        "dictionary": {**dictionary_stats, **coverage},
        "metrics": metrics,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"train_rows": len(train), "held_out_rows": len(holdout), "scored": len(scorable),
                      "dictionary": report["dictionary"], "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
