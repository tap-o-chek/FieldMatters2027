"""Audit YakutMorph folder 102 and measure its value as an auxiliary morphology lookup."""

import argparse
import runpy
from collections import Counter, defaultdict
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import EVALUATOR_FILE, ROOT
from scripts.compare_existing_set_hybrids import word_positions
from scripts.evaluate_new_set_external import NEAR_MIN_LENGTH, NEAR_THRESHOLD, overlap
from scripts.evaluate_surprise_translation import CONTROL
from scripts.existing_set_data import read_csv, sha256
from scripts.mac_decode_ablation import read_json
from scripts.run_existing_set import save_json
from scripts.run_surprise_glossing import SURPRISE, key, training_data

REVISION = "3d3da9ced237f3320140702270712e5ba34a6eee"
URL = f"https://raw.githubusercontent.com/nicolascortegoso/yakutmorph_dataset/{REVISION}/102/processed/01_0001.json"
SHA256 = "f358b9fb9d4dff3b5c7482cf4f95270b67eecaaa8fa1abfe821fdad444ded4bb"
SHARED_TAGS = {"ACC", "DAT", "ABL", "LOC", "INS", "GEN", "PL", "NEG", "POSS.1SG", "POSS.2SG", "POSS.3SG"}


def analyses(rows):
    by_form = defaultdict(set)
    occurrences = 0
    for row in rows:
        for token in row["parses"]:
            surface = key(token["text"])
            root = token.get("root")
            if surface and root:
                affixes = tuple(part for part in (token.get("affixes") or "").split("+") if part)
                by_form[surface].add((root, affixes))
                occurrences += 1
    return {surface: next(iter(parses)) for surface, parses in by_form.items() if len(parses) == 1}, {
        "analysed_tokens": occurrences, "surface_types": len(by_form),
        "ambiguous_types": sum(len(parses) > 1 for parses in by_form.values()),
    }


def words(row):
    tokens = row["transcription"].split()
    return [tokens[i] for i in word_positions(tokens)]


def coverage(rows, inventory):
    values = [inventory.get(key(word)) for row in rows for word in words(row)]
    return {"word_positions": len(values), "matched_surface": sum(bool(v) for v in values),
            "matched_with_affixes": sum(bool(v and v[1]) for v in values)}


def guard_affixes(row, prediction, inventory):
    source = words(row)
    parts = gloss_string_to_word_glosses(prediction)
    if len(source) != len(parts):
        return prediction
    result = []
    for word, gloss in zip(source, parts, strict=True):
        found = inventory.get(key(word))
        stem, sep, tail = gloss.partition("-")
        if (found and found[1] and all(tag in SHARED_TAGS for tag in found[1])
                and sep and all(tag.upper() in SHARED_TAGS for tag in tail.split("-"))):
            tags = found[1] if tail.isupper() else tuple(tag.lower() for tag in found[1])
            gloss = "-".join((stem, *tags))
        result.append(gloss)
    return " ".join(result) if result != parts else prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Use a new report path")
    if sha256(args.input) != SHA256:
        raise ValueError("Unexpected YakutMorph revision or content")
    data = read_json(args.input)
    if len(data) != 299 or len({r["id"] for r in data}) != len(data):
        raise ValueError("Expected 299 distinct YakutMorph record IDs")
    paths = {split: SURPRISE / name for split, name in (("dev", "dev_sakha.csv"), ("test", "sakha_test.csv"))}
    official = {split: read_csv(path) for split, path in paths.items()}
    refs = {split: {key(row["transcription"]) for row in rows} for split, rows in official.items()}
    earlier, prior_audit = training_data(official["dev"], official["test"])
    prior_refs = {key(row["transcription"]) for row in earlier}
    matches = {}
    for name, references in {**refs, "previous_polygloss_train": prior_refs}.items():
        matches[name] = [{"id": row["id"], "kind": found} for row in data
                         if (found := overlap(key(row["sah"]), references))]
    blocked = {record["id"] for split in refs for record in matches[split]}
    seen = set()
    selected = []
    for row in data:
        normalized = key(row["sah"])
        if row["id"] not in blocked and normalized and normalized not in seen:
            selected.append(row)
            seen.add(normalized)
    novel = sum(not overlap(key(row["sah"]), prior_refs) for row in selected)
    inventory, info = analyses(selected)
    stored = read_json(CONTROL / "dev-predictions.json")
    control = [row["polygloss"] for row in stored[:len(official["dev"])]]
    candidate = [guard_affixes(row, prediction, inventory) for row, prediction in
                 zip(official["dev"], control, strict=True)]
    scorer = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]
    gold = [row["glosses"] for row in official["dev"]]
    scores = {"polygloss": scorer(control, gold), "with_ud_affix_constraints": scorer(candidate, gold)}
    if scores["polygloss"] != read_json(CONTROL / "report.json")["dev_metrics"]["sakha"]["polygloss"]:
        raise ValueError("The archived control did not reproduce")
    report = {"source_url": URL, "sha256": SHA256, "source_attribution": data[0]["source"],
              "licence_of_ud_sentences": "CC BY-SA 4.0", "rows": len(data),
              "match_policy": {"normalization": "Sakha romanization and normalized alphanumeric characters",
                               "near_threshold": NEAR_THRESHOLD, "min_characters": NEAR_MIN_LENGTH},
              "reference_rows": {**{split: len(rows) for split, rows in official.items()}, "previous_polygloss_train": len(earlier)},
              "reference_hashes": {**{str(path.relative_to(ROOT)): sha256(path) for path in paths.values()},
                                   **prior_audit["input_sha256"]},
              "matches": matches, "deduplicated_unblocked_rows": len(selected), "additional_unique_rows": novel,
              "analyses": {**info, "unambiguous_surface_types": len(inventory)},
              "surface_coverage": {split: coverage(rows, inventory) for split, rows in official.items()},
              "dev_metrics": scores, "dev_changed_rows": sum(a != b for a, b in zip(control, candidate, strict=True))}
    save_json(args.report, report)
    print(f"Verified {len(data)} UD records, {len(selected)} unique eligible, {novel} new relative to earlier train")


if __name__ == "__main__":
    main()
