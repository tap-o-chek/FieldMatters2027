#!/usr/bin/env python3
"""Write a local prediction CSV from a policy selected on existing_set dev."""

import argparse
import csv
import fcntl
import io
import json
import os
import signal
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import scripts.run_existing_set as core
from scripts.adapt_word_existing_set import expanded_words, experiment_dir
from scripts.existing_set_data import LANGUAGES, prepare, sha256
from scripts.refine_existing_set import CHECKPOINTS, Inference, configure, project, requests


def select_policy(report, expanded=None):
    candidates = [(record["macro_mer"], policy, False) for policy, record in report["metrics"].items()]
    if expanded:
        candidates += [(record["macro_mer"], policy, True) for policy, record in expanded["metrics"].items()]
    return min(candidates, key=lambda item: item[0])


def template(source):
    with source.open("rb") as stream:
        header = stream.readline()
    encoding = "utf-8-sig" if header.startswith(b"\xef\xbb\xbf") else "utf-8"
    newline = "\r\n" if header.endswith(b"\r\n") else "\n"
    with source.open(encoding=encoding, newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames
        rows = list(reader)
    if fields is None or len(fields) != len(set(fields)) or "glosses" not in fields:
        raise ValueError("Invalid CSV template header")
    if any(None in row or row["glosses"] or row["segmentation"] for row in rows):
        raise ValueError("Expected the original template with empty target columns")
    return encoding, newline, fields, rows


def validate_shape(fields, ref_rows, found_fields, found_rows):
    if fields != found_fields or len(ref_rows) != len(found_rows):
        raise ValueError("Column order or record count changed")
    for i, (original, new) in enumerate(zip(ref_rows, found_rows, strict=True), start=1):
        if set(new) != set(original) or not new["glosses"].strip() or "\x00" in new["glosses"]:
            raise ValueError(f"Invalid output fields or glosses at record {i}")
        if any(new[field] != original[field] for field in fields if field != "glosses"):
            raise ValueError(f"Non-target value changed at record {i}")


def write_csv(output, encoding, newline, fields, rows, glosses):
    with NamedTemporaryFile(dir=output.parent, prefix=".predictions-", delete=False) as binary:
        tmp = Path(binary.name)
        try:
            with io.TextIOWrapper(binary, encoding=encoding, newline="") as text:
                writer = csv.DictWriter(text, fieldnames=fields, lineterminator=newline)
                writer.writeheader()
                for row, gloss in zip(rows, glosses, strict=True):
                    writer.writerow({**row, "glosses": gloss})
                text.flush()
                os.fsync(text.fileno())
            with tmp.open(encoding=encoding, newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                validate_shape(fields, rows, reader.fieldnames, list(reader))
            os.link(tmp, output)
        finally:
            tmp.unlink(missing_ok=True)


def generate(inf, policy, checkpoints, prompts, originals, accents):
    if policy == "consensus":
        candidates, _ = inf.compare(checkpoints, prompts, originals, accents)
        return candidates[policy]
    if policy not in {"context", "primary", "primary_then_context", "accent_primary"}:
        raise ValueError(f"Unexpected policy {policy}")
    checkpoint = "context" if policy == "context" else "primary"
    model = inf.model(checkpoints[checkpoint])
    predictions = inf.generate(model, prompts, "export_word_glosses")
    del model
    inf.clean()
    if policy == "primary_then_context":
        missing = [i for i, word in enumerate(predictions) if not word]
        model = inf.model(checkpoints["context"])
        alternatives = inf.generate(model, [prompts[i] for i in missing], "export_context_fallback")
        del model
        inf.clean()
        for index, word in zip(missing, alternatives, strict=True):
            predictions[index] = word
    if policy == "accent_primary":
        predictions = [accent or guess for accent, guess in zip(accents, predictions, strict=True)]
    return [guess or token for guess, token in zip(predictions, originals, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refinement", type=Path, help="Completed run containing refine-dev.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Default to the dev evaluation device")
    args = parser.parse_args()
    os.chdir(core.ROOT)
    root = (core.ROOT / "experiments").resolve()
    if not root.is_relative_to(core.ROOT):
        parser.error("Experiment root must stay within the project")
    refine = experiment_dir(args.refinement, root)
    report = json.loads((refine / "refine-dev.json").read_text())
    source = experiment_dir(core.ROOT / report["source"], root)
    extra_report = refine / "expanded-lookup-dev.json"
    expanded = json.loads(extra_report.read_text()) if extra_report.is_file() else None
    dev_mer, policy, use_expansion = select_policy(report, expanded)
    if json.loads((refine / "status.json").read_text())["state"] != "completed":
        raise ValueError("Refinement must complete before export")
    with (core.ROOT / ".existing-set-a100.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, core.stop_requested)
        signal.signal(signal.SIGINT, core.stop_requested)
        data = prepare(core.ROOT, broad_limit=1, seed=core.SEED)
        audit_names = ("official_dev", "evaluator", "train", "dev", "test")
        if any(data.manifest[name]["sha256"] != report["data"][name] for name in audit_names):
            raise ValueError("The export data differs from the dev audit")
        input_entry = data.manifest["official_test"]
        test = (core.ROOT / input_entry["path"]).resolve()
        if not test.is_relative_to(core.ROOT):
            raise ValueError("The CSV is outside the project")
        encoding, newline, fields, rows = template(test)
        languages = Counter(row["glottocode"] for row in rows)
        keys = {(row["glottocode"], row["id"]) for row in rows}
        if len(rows) != 1025 or len(keys) != len(rows) or set(languages) != set(LANGUAGES):
            raise ValueError("The existing_set CSV must have 1025 unique examples in five languages")
        checkpoints = {name: source / file for name, file in CHECKPOINTS.items()}
        for name, checkpoint in checkpoints.items():
            if sha256(checkpoint) != report["checkpoint_sha256"][name]:
                raise ValueError(f"Checkpoint changed since dev evaluation: {name}")
        directory = refine / f"export-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
        directory.mkdir(exist_ok=False)
        device, gpu, base = configure(directory, args.device or report["device"])
        core.log(f"Export using {policy}, expanded lexicon={use_expansion}, dev MER={dev_mer:.6f}, device={device}")
        inf = Inference(directory, device, gpu, base)
        positions, originals, prompts, accents, tokens = requests(data, rows)
        predictions = generate(inf, policy, checkpoints, prompts, originals, accents)
        if use_expansion:
            _, forms, _ = expanded_words(data)
            predictions = [
                forms.get((rows[i]["glottocode"], unicodedata.normalize("NFC", word).casefold()), chosen)
                for (i, _), word, chosen in zip(positions, originals, predictions, strict=True)
            ]
        answer = directory / "existing_set_predictions.csv"
        if sha256(test) != input_entry["sha256"]:
            raise ValueError("The input file changed during export")
        write_csv(answer, encoding, newline, fields, rows, project(tokens, positions, predictions))
        core.save_json(directory / "manifest.json", {
            "input": input_entry, "output": {"name": answer.name, "sha256": sha256(answer)},
            "policy": policy, "expanded_lexicon": use_expansion, "dev_mer": dev_mer,
            "device": device, "languages": dict(languages), "rows": len(rows),
            "source_run": report["source"], "refinement": refine.name,
            "checkpoint_sha256": report["checkpoint_sha256"],
        })
        core.save_json(directory / "status.json", {"state": "completed", "rows": len(rows), "updated": core.utc_now()})
        core.log(str(answer))


if __name__ == "__main__":
    main()
