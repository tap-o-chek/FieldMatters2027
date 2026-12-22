"""Check transcripts in the published GlossLM model-card train split for overlap."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from pyarrow.parquet import ParquetFile

from scripts.audit_new_set import GLOSSLM, OFFICIAL, PHASE2, ROOT, TEST_FILE
from scripts.existing_set_data import corpus_rows, read_csv, sha256, text_key

MODEL_REVISION = "3b35b58c4d81f21653f8b36e195bc2571eecc582"
TRAIN_REVISION = "d6323debae1ddb6724b281331151991ba3abae8d"
TRAIN_SHA256 = "ee810e81a41d6b28b437a8e585707fcd05e1cb6693bd0f7bc186be7419f0c03e"
TRAIN_BYTES = 29_358_871
TRAIN_URL = (f"https://huggingface.co/datasets/lecslab/glosslm-corpus-split/resolve/{TRAIN_REVISION}"
             "/data/train-00000-of-00001.parquet")
PRIOR_AUDIT = ROOT / "experiments/polygloss-overlap-audit-20261209.json"


def evaluation_inputs():
    base = OFFICIAL / "data"
    files = {
        "existing_dev": [base / "phase_1/st_phase_1_dev.csv"],
        "existing_test": [base / "phase_3/existing_set/existing_set_test.csv"],
        "new_dev": sorted(PHASE2.glob("*/dev_*.csv")),
        "new_test": [TEST_FILE],
        "sakha_dev": [base / "surprise/dev_sakha.csv"],
        "sakha_test": [base / "surprise/sakha_test.csv"],
        "shughni_dev": [base / "surprise/dev_shughni.csv"],
        "shughni_test": [base / "surprise/shughni_test.csv"],
    }
    queries = {split: [(row["glottocode"], text_key(row["transcription"]))
                       for path in paths for row in read_csv(path)] for split, paths in files.items()}
    if list(map(len, queries.values())) != [631, 1025, 752, 781, 2, 44, 2, 150]:
        raise ValueError("The official split counts have changed")
    hashes = {str(path.relative_to(ROOT)): sha256(path) for paths in files.values() for path in paths}
    return queries, hashes


def audit(path, queries):
    corpus = ParquetFile(path)
    languages = defaultdict(set)
    for rows in queries.values():
        for language, transcript in rows:
            if transcript:
                languages[transcript].add(language)
    target_languages = set().union(*languages.values())
    all_codes, sources = defaultdict(set), defaultdict(set)
    frequencies = Counter()
    for row in corpus_rows(path, ["glottocode", "transcription", "source", "is_segmented"]):
        language = row["glottocode"]
        if language in target_languages:
            frequencies[language] += 1
        normalized = text_key(row["transcription"])
        if normalized not in languages:
            continue
        all_codes[normalized].add(language)
        if language in languages[normalized]:
            sources[(language, normalized)].add((row["source"], str(row["is_segmented"]).casefold()))

    counts = {}
    for split, rows in queries.items():
        exact, variants = Counter(), Counter()
        same_code_indices = []
        for index, (language, normalized) in enumerate(rows):
            entries = sources.get((language, normalized), ())
            if entries:
                exact[language] += 1
                same_code_indices.append(index)
            for source, segmented in entries:
                variants[f"{language} | {source} | {segmented}"] += 1
        cross_code = [{"evaluation_index": index, "evaluation_code": language, "normalized_characters": len(normalized),
                       "corpus_codes": sorted(code or "unspecified" for code in all_codes[normalized])}
                      for index, (language, normalized) in enumerate(rows)
                      if normalized in all_codes and (language, normalized) not in sources]
        counts[split] = {"rows": len(rows), "same_code": exact, "same_code_indices": same_code_indices,
                         "source_and_segmentation": variants,
                         "other_code_only": len(cross_code), "other_code_details": cross_code}
    return {"rows": corpus.metadata.num_rows, "audited_language_frequency": frequencies, "overlap": counts}


def download(path):
    request = Request(TRAIN_URL, headers={"User-Agent": "FieldMatters-local-verification"})
    size = 0
    with urlopen(request, timeout=30) as response, path.open("xb") as stream:
        for block in iter(lambda: response.read1(256 * 1024), b""):
            size += len(block)
            if size > TRAIN_BYTES:
                raise ValueError("Unexpected size of the published train shard")
            stream.write(block)
    if size != TRAIN_BYTES or sha256(path) != TRAIN_SHA256:
        raise ValueError("Published train shard does not match Hugging Face metadata")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="New JSON file under experiments")
    args = parser.parse_args()
    output = args.report.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "experiments") or output.suffix != ".json":
        parser.error("Use a new JSON file under experiments")
    queries, input_hashes = evaluation_inputs()
    prior = json.loads(PRIOR_AUDIT.read_text())["corpora"]["glosslm_local_train"]
    if sha256(GLOSSLM) != prior["sha256"]:
        raise ValueError("The locally audited full corpus has changed")
    full = audit(GLOSSLM, queries)
    if any(full["overlap"][split]["same_code"] != counts for split, counts in prior["same_code"].items()):
        raise ValueError("The prior exact-overlap results did not reproduce")
    with TemporaryDirectory(prefix="fieldmatters-glosslm-") as temporary:
        path = Path(temporary) / "train.parquet"
        download(path)
        print(f"Verified {path.stat().st_size:,} bytes for the published train split", flush=True)
        published = audit(path, queries)
    report = {"model": {"id": "lecslab/glosslm", "revision": MODEL_REVISION,
                        "dataset_named_on_card": "lecslab/glosslm-corpus-split"},
              "comparison": "Normalized transcription only, with same and different Glottocodes counted separately",
              "official_input_sha256": input_hashes,
              "published_train": {"url": TRAIN_URL, "sha256": TRAIN_SHA256, **published},
              "local_full_corpus": {"file": str(GLOSSLM.relative_to(ROOT)), "sha256": prior["sha256"], **full}}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Audited {published['rows']:,} published train rows", flush=True)


if __name__ == "__main__":
    main()
