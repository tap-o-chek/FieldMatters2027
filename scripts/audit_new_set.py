"""Inventory allowed new_set data and score an exact train-only lookup on dev."""

import json
import runpy
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from scripts.existing_set_data import TEXT_COLUMNS, corpus_rows, known, read_csv, sha256, text_key

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "data/ST2027-main"
LANGUAGES = ("amis1246", "even1260", "japh1234", "mukr1239", "tsou1248")
PHASE2 = OFFICIAL / "data/phase_2"
POLYGLOSS = ROOT / "data/polygloss-corpus/data"
GLOSSLM = ROOT / "data/glosslm-corpus/data/train-00000-of-00001.parquet"
TEST_FILE = OFFICIAL / "data/phase_3/new_set/new_set_test.csv"
EVALUATOR_FILE = OFFICIAL / "evaluation.py"


def load_data():
    dev_files = sorted(PHASE2.glob("*/dev_*.csv"))
    japhug_train = PHASE2 / "japhug/train_japhug.csv"
    poly_holdout = [POLYGLOSS / f"{split}-00000-of-00001.parquet" for split in ("dev", "test")]
    poly_train = POLYGLOSS / "train-00000-of-00001.parquet"
    dev, test = [row for path in dev_files for row in read_csv(path)], read_csv(TEST_FILE)
    assert {row["glottocode"] for row in dev} == {row["glottocode"] for row in test} == set(LANGUAGES)
    assert all(row["glosses"].strip() for row in dev)
    assert len(test) == 781 and all(not (row["glosses"] or row["segmentation"]) for row in test)

    def identity(row):
        return row["glottocode"], row["source"], str(row["id"])

    def sentence(row):
        return row["glottocode"], text_key(row["transcription"])

    blocked_text, blocked_ids = set(), set()
    for rows in [dev, test, *(corpus_rows(path, list(TEXT_COLUMNS)) for path in poly_holdout)]:
        for row in rows:
            if row["glottocode"] in LANGUAGES:
                blocked_text.add(sentence(row))
                if row["source"] and row["id"]:
                    blocked_ids.add(identity(row))

    columns = [*TEXT_COLUMNS, "glosses", "translation"]
    glosslm_rows = (row for row in corpus_rows(GLOSSLM, [*columns, "is_segmented"]) if row["is_segmented"] != "yes")
    inventories = {lang: {"usable_in_source": Counter(), "added_to_union": Counter()} for lang in LANGUAGES}
    union = {}
    for source, rows in [("ST2027", read_csv(japhug_train)), ("PolyGloss", corpus_rows(poly_train, [*columns, "segmentation"])),
                         ("GlossLM", glosslm_rows)]:
        unique = set()
        for row in rows:
            lang = row["glottocode"]
            if lang not in inventories or not (row["glosses"] or "").strip():
                continue
            key = sentence(row)
            if not key[1] or key in blocked_text or identity(row) in blocked_ids or key in unique:
                continue
            unique.add(key)
            inventories[lang]["usable_in_source"][source] += 1
            if key not in union:
                union[key] = row
                inventories[lang]["added_to_union"][source] += 1

    files = [*dev_files, TEST_FILE, japhug_train, EVALUATOR_FILE, poly_train, *poly_holdout, GLOSSLM]
    return dev, test, union, inventories, files


def count_forms(union):
    word_counts = {lang: defaultdict(Counter) for lang in LANGUAGES}
    for (lang, _), row in union.items():
        tokens, glosses = row["transcription"].split(), row["glosses"].split()
        if len(tokens) == len(glosses):
            for token, gloss in zip(tokens, glosses, strict=True):
                form = unicodedata.normalize("NFC", token).casefold()
                word_counts[lang][form][gloss] += 1
    return word_counts


def audit():
    dev, test, union, inventories, files = load_data()
    word_counts = count_forms(union)
    evaluate = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]
    for lang in LANGUAGES:
        dev_rows = [row for row in dev if row["glottocode"] == lang]
        lexicon = {token: min(counts, key=lambda gloss: (-counts[gloss], gloss))
                   for token, counts in word_counts[lang].items()}
        predictions = [" ".join(known(lexicon, token) or token for token in row["transcription"].split())
                       for row in dev_rows]
        scores = evaluate(predictions, [row["glosses"] for row in dev_rows])
        inventories[lang].update(
            unique_train=sum(inventories[lang]["added_to_union"].values()),
            dev_rows=len(dev_rows), test_rows=sum(row["glottocode"] == lang for row in test),
            lexicon_types=len(lexicon),
            dev_lookup={metric: value["micro"] if isinstance(value, dict) else value
                        for metric, value in scores.items()},
        )
    return {"by_language": inventories,
            "dev_macro_mer": mean(row["dev_lookup"]["MER"] for row in inventories.values()),
            "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in files}}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
