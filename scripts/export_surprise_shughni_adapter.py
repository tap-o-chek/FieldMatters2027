"""Package the audited Shughni adaptation and the existing Sakha predictions."""

import argparse
import csv
import gc
import io
from pathlib import Path
from zipfile import ZipFile

from glossing.igt import gloss_string_to_word_glosses

from scripts.evaluate_polygloss_new_set import decode
from scripts.evaluate_shughni_polygloss_adapter import CONTROL, prepare
from scripts.evaluate_shughni_polygloss_dictionary import (
    PIVOT, ROOT, SURPRISE, Generator, interpolate, pivot_available, read_csv, read_json, sha256, text_key,
)
from scripts.run_existing_set import log, save_json
from scripts.run_surprise_glossing import LANGUAGES, package

ADAPTATION = ROOT / "experiments/shughni-polygloss-adapter-20261211-batch2"
PREVIOUS_ARCHIVE = PIVOT / "surprise_submission.zip"


def previous_rows(path):
    with ZipFile(path) as archive, archive.open("predictions.csv") as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, default=10)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.minutes < 1 or ROOT / "experiments" not in directory.parents or directory.exists():
        parser.error("Use a positive time limit and a new directory under experiments")

    adaptation = read_json(ADAPTATION / "report.json")
    if sha256(CONTROL / "report.json") != adaptation["control_report_sha256"] or any(
        sha256(ADAPTATION / name) != digest for name, digest in adaptation["artifact_sha256"].items()
    ):
        raise ValueError("Adapter or experiment files differ from the evaluated run")
    split, _, _, _, _, lexicon = prepare()
    if adaptation["input_sha256"] != split["input_sha256"]:
        raise ValueError("Adapter inputs differ from the audited training split")

    previous = read_json(PIVOT / "report.json")
    old = previous_rows(PREVIOUS_ARCHIVE)
    if sha256(PREVIOUS_ARCHIVE) != previous["output_sha256"][PREVIOUS_ARCHIVE.name]:
        raise ValueError("The previous surprise ZIP failed its SHA-256 check")
    paths = {language: SURPRISE / f"{language}_test.csv" for language in LANGUAGES}
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths.values()}
    if any(previous["input_sha256"].get(name) != digest for name, digest in hashes.items()):
        raise ValueError("The surprise test templates changed")
    test = {language: read_csv(path) for language, path in paths.items()}
    if tuple(map(len, test.values())) != (44, 150) or any(
        row["glosses"] or row["segmentation"] for rows in test.values() for row in rows
    ):
        raise ValueError("Expected the original unlabelled surprise test templates")
    prior_sakha = old[:len(test["sakha"])]
    if [row["id"] for row in prior_sakha] != [row["id"] for row in test["sakha"]]:
        raise ValueError("The previous Sakha ID order differs from the test template")
    prior_shughni = old[len(prior_sakha):]
    if [row["id"] for row in prior_shughni] != [row["id"] for row in test["shughni"]]:
        raise ValueError("The previous Shughni ID order differs from the test template")

    directory.mkdir()
    save_json(directory / "status.json", {"phase": "translation"})
    qwen = Generator(args.minutes, 8)
    queries = pivot_available(qwen, test["shughni"])
    torch = qwen.torch
    del qwen
    gc.collect()
    torch.mps.empty_cache()

    raw, weights_hash, peak = decode(directory, queries, 12, args.minutes, adapter=ADAPTATION / "adapter")
    if weights_hash != adaptation["base"][2]:
        raise ValueError("PolyGloss base weights differ from those used in the adapter experiment")
    rows = test["shughni"]
    fallback = [" ".join(row["transcription"].split()) for row in rows]
    variants, _, counts = interpolate(rows, raw, lexicon, fallback)
    shughni = variants["hybrid"]
    if any(
        len(gloss_string_to_word_glosses(answer)) != sum(bool(text_key(word)) for word in row["transcription"].split())
        for row, answer in zip(rows, shughni, strict=True)
    ):
        raise ValueError("A Shughni prediction does not match the source word count")

    outputs = {"sakha": [{"selected": row["glosses"]} for row in prior_sakha],
               "shughni": [{"selected": answer} for answer in shughni]}
    output_hashes = package(directory, test, outputs, dict.fromkeys(LANGUAGES, "selected"), hashes)
    if previous_rows(directory / "surprise_submission.zip")[:len(prior_sakha)] != prior_sakha:
        raise ValueError("Sakha output differs from the previous ZIP")
    save_json(directory / "report.json", {
        "data_disclosure": "Unapproved external glossed Shughni corpus from Pamiri Online",
        "sources": {"sakha": "unchanged predictions from the previous surprise ZIP",
                    "shughni": "PolyGloss with the evaluated LoRA adapter and Pamiri Online dictionary"},
        "pamiri_excluded_source_texts": split["excluded_articles"], "pamiri_dictionary": split["dictionary"],
        "adapter_report_sha256": sha256(ADAPTATION / "report.json"),
        "adapter_sha256": adaptation["artifact_sha256"]["adapter/adapter_model.safetensors"],
        "previous_zip_sha256": sha256(PREVIOUS_ARCHIVE), "input_sha256": hashes, "output_sha256": output_hashes,
        "shughni_changed_rows": sum(answer != row["glosses"] for answer, row in zip(shughni, prior_shughni, strict=True)),
        "shughni_coverage": counts, "shughni_completed": sum(item["completed"] for item in raw),
        "english_translations": sum(row["metalanguage"] == "English" for row in queries),
        "sampled_polygloss_peak_mps_gib": peak, "codabench_mer": None,
    })
    save_json(directory / "status.json", {"state": "completed", "zip_exported": True})
    log(f"Created {directory / 'surprise_submission.zip'}")


if __name__ == "__main__":
    main()
