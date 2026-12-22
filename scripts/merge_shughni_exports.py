"""Merge cumulative Pamiri concordance exports without repeating texts or sentences."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.evaluate_new_set_external import overlap, transcript_key
from scripts.evaluate_shughni_lookup import RECORD_BOUNDARY
from scripts.existing_set_data import read_csv, sha256
from scripts.run_existing_set import save_json
from scripts.run_surprise_glossing import ROOT, SURPRISE

EXPORT_NAME = re.compile(r"results-(\d+)(?:-(\d+))?\.csv")
FIELD = re.compile(r"\[([^:]+):\s*(.*)\]", re.DOTALL)
TOKEN = re.compile(r"\{\{.*?\}\}", re.DOTALL)


def parse_record(record):
    fields = record.split("\t")
    if len(fields) < 20 or not fields[0].strip():
        raise ValueError("Incomplete Pamiri record")
    metadata = {}
    for field in fields[1:17]:
        match = FIELD.fullmatch(field.strip())
        if not match or match[1] in metadata:
            raise ValueError("Unrecognized or repeated Pamiri metadata field")
        metadata[match[1]] = match[2].strip()
    starts = [i for i in range(17, len(fields)) if TOKEN.search(fields[i])]
    if not starts or starts[0] != 17:
        raise ValueError("Missing transcription in Pamiri record")
    candidates = {tuple(value.strip() for value in fields[i:j]) for i, j in
                  zip(starts, starts[1:] + [len(fields)], strict=True)}
    if len(candidates) != 1:
        raise ValueError("Conflicting payloads in Pamiri record")
    data, = candidates
    if len(data) not in (3, 4):
        raise ValueError("Unexpected number of annotation tiers in Pamiri record")
    words, *translation, segmentation, glosses = data
    sentence = {"transcription": words.replace("{{", "").replace("}}", ""),
                "translation": translation[0] if translation else "", "segmentation": segmentation,
                "glosses": glosses, "speaker": metadata.pop("speaker", "")}
    return fields[0].strip(), metadata, sentence, len(starts) - 1


def merge(directory):
    matched = [(match, file) for file in directory.glob("results-*.csv")
               if (match := EXPORT_NAME.fullmatch(file.name))]
    files = [file for match, file in sorted(matched, key=lambda item: (int(item[0][2] or 1), int(item[0][1])))]
    if not files:
        raise ValueError("No Pamiri exports named results-*.csv were found")
    articles, seen = {}, {}
    stats = Counter()
    sources = {}
    for file in files:
        records = RECORD_BOUNDARY.split(file.read_text(encoding="utf-8-sig").strip("\n"))
        sources[file.name] = {"sha256": sha256(file), "records": len(records)}
        for index, record in enumerate(records, 1):
            try:
                title, metadata, sentence, repeated = parse_record(record)
            except ValueError as error:
                raise ValueError(f"{file.name} record {index}: {error}") from error
            stats["raw_records"] += 1
            stats["repeated_payloads_inside_records"] += repeated
            identity = transcript_key(sentence["transcription"])
            if not identity:
                raise ValueError(f"{file.name} record {index} has an empty transcript")
            article = articles.setdefault(title, {"title": title, "metadata": metadata, "sentences": []})
            if article["metadata"] != metadata:
                raise ValueError(f"Conflicting source metadata for {title!r}")
            if identity in seen:
                if seen[identity] != (title, sentence):
                    raise ValueError(f"Conflicting versions of a transcript in {file.name} record {index}")
                stats["duplicate_records"] += 1
                continue
            seen[identity] = (title, sentence)
            article["sentences"].append(sentence)
    return list(articles.values()), sources, stats


def audit_overlap(articles):
    result = {}
    for split, name in (("dev", "dev_shughni.csv"), ("test", "shughni_test.csv")):
        path = SURPRISE / name
        rows = read_csv(path)
        references = {transcript_key(row["transcription"]) for row in rows}
        affected, counts = [], Counter()
        for article in articles:
            found = Counter()
            for sentence in article["sentences"]:
                if match := overlap(transcript_key(sentence["transcription"]), references):
                    found[match] += 1
            if found:
                counts.update(found)
                affected.append({"title": article["title"], "matches": found})
        result[split] = {"compared_rows": len(rows), "sha256": sha256(path), "matches": counts, "articles": affected}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    directory, report = args.directory.resolve(), args.report.resolve()
    output = directory / "articles.jsonl"
    if ROOT / "data" not in directory.parents or ROOT / "experiments" not in report.parents:
        parser.error("Use a source folder under data and a report under experiments")
    if output.exists() or report.exists():
        parser.error("The output or report already exists")
    articles, sources, counts = merge(directory)
    counts.update(articles=len(articles), unique_sentences=counts["raw_records"] - counts["duplicate_records"])
    if counts["unique_sentences"] != sum(len(article["sentences"]) for article in articles):
        raise ValueError("Record accounting differs from the consolidated file")
    audit = audit_overlap(articles)
    with NamedTemporaryFile(dir=directory, encoding="utf-8", mode="w", delete=False) as stream:
        scratch = Path(stream.name)
        for article in articles:
            stream.write(json.dumps(article, ensure_ascii=False) + "\n")
    try:
        with scratch.open(encoding="utf-8") as stream:
            if [json.loads(line) for line in stream] != articles:
                raise ValueError("The consolidated JSONL did not round-trip")
        scratch.replace(output)
    finally:
        scratch.unlink(missing_ok=True)
    save_json(report, {"inputs": sources, "counts": counts, "evaluation_transcript_overlap": audit,
                       "output": str(output.relative_to(ROOT)), "output_sha256": sha256(output)})
    print(dict(counts))


if __name__ == "__main__":
    main()
