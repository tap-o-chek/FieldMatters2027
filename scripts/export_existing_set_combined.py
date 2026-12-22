"""Apply the validated train-only Gitksan, Nyangbo and Ainu rules to the existing export."""

import argparse
import csv
import io
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from glossing.igt import gloss_string_to_word_glosses

from scripts.adapt_word_existing_set import expanded_words
from scripts.compare_sigmorphon_2023 import recover_forms
from scripts.evaluate_gitksan_morphology import GITKSAN, aligned_analyses, lexicon, proposals
from scripts.existing_set_data import evaluate, sha256
from scripts.export_existing_set import template, validate_shape, write_csv
from scripts.mac_decode_ablation import REFINEMENT, ROOT, form_key, load_dev, read_json
from scripts.refine_existing_set import project
from scripts.run_existing_set import log, save_json

ORIGINAL = REFINEMENT / "export-20261201T084824451167Z"
GITKSAN_RUN = ROOT / "experiments/gitksan-morphology-20261210"
RECOVERY_REPORT = ROOT / "experiments/existing-set-sigmorphon-comparison-20261210.json"
RECOVERY_LANGUAGES = {"nyan1302", "ainu1240"}


def combined_predictions(data, rows, incumbent, candidates, recovered, prior):
    predictions, changes = [], Counter()
    for row, old in zip(rows, incumbent, strict=True):
        language = row["glottocode"]
        words, glosses = row["transcription"].split(), old.split()
        if len(words) != len(glosses):
            raise ValueError(f"Word groups do not align in the original export for {row['id']}")
        if language == GITKSAN or language in RECOVERY_LANGUAGES:
            for i, word in enumerate(words):
                form = form_key(word)
                if form in data.lexicon[language] or (language, form) in prior:
                    continue
                proposed = candidates(word) if language == GITKSAN else recovered.get((language, form))
                if proposed and proposed != glosses[i]:
                    glosses[i] = proposed
                    changes[language] += 1
        predictions.append(" ".join(glosses))
    return predictions, changes


def package(directory, data, substitute, original_manifest):
    source = ROOT / original_manifest["input"]["path"]
    original_csv = ORIGINAL / original_manifest["output"]["name"]
    if data.manifest["official_test"]["sha256"] != original_manifest["input"]["sha256"]:
        raise ValueError("The test template differs from the original export")
    if sha256(original_csv) != original_manifest["output"]["sha256"]:
        raise ValueError("The original predictions differ from their manifest")
    encoding, newline, fields, rows = template(source)
    with original_csv.open(encoding=encoding, newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        original_rows = list(reader)
    validate_shape(fields, rows, reader.fieldnames, original_rows)
    languages = Counter(row["glottocode"] for row in rows)
    if languages != original_manifest["languages"] or len({(row["glottocode"], row["id"]) for row in rows}) != 1025:
        raise ValueError("Expected all 1,025 unique test rows with the audited language counts")

    predictions, changes = substitute(rows, [row["glosses"] for row in original_rows])
    if not all(gloss_string_to_word_glosses(line) for line in predictions):
        raise ValueError("Expected a scorable gloss for every row")
    csv_path = directory / "predictions.csv"
    write_csv(csv_path, encoding, newline, fields, rows, predictions)
    payload = csv_path.read_bytes()
    archive = directory / "existing_set_submission.zip"
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zipped:
        zipped.writestr(ZipInfo(csv_path.name), payload, compress_type=ZIP_DEFLATED)
    with ZipFile(buffer) as zipped:
        if zipped.namelist() != [csv_path.name] or zipped.testzip() or zipped.read(csv_path.name) != payload:
            raise ValueError("The ZIP did not round-trip to predictions.csv")
    with archive.open("xb") as stream:
        stream.write(buffer.getvalue())
    return {"rows": len(rows), "languages": languages, "changed_test_words": changes,
            "original_csv": str(original_csv.relative_to(ROOT)), "original_csv_sha256": sha256(original_csv),
            "output_sha256": {path.name: sha256(path) for path in (csv_path, archive)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New experiment directory under experiments")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not directory.is_relative_to(ROOT / "experiments"):
        parser.error("Use a new directory under experiments")
    directory.mkdir()
    data, fixed, unknown, ensemble, _, control, _ = load_dev()
    original_manifest = read_json(ORIGINAL / "manifest.json")
    if original_manifest["policy"] != "consensus" or not original_manifest["expanded_lexicon"]:
        raise ValueError("Expected the original consensus export with the expanded lexicon")
    if not math.isclose(control["macro_mer"], original_manifest["dev_mer"], abs_tol=1e-12):
        raise ValueError("Dev and export baselines differ")
    positions = [item[1] for item in unknown]
    incumbent = project(fixed, positions, ensemble)
    _, prior, _ = expanded_words(data)
    recovered, _ = recover_forms(data)
    morphology = lexicon(aligned_analyses(data)[0])

    @lru_cache(maxsize=None)
    def candidate(word):
        options = proposals(word, *morphology)
        return options[0].gloss if len(options) == 1 else None

    def substitute(rows, predictions):
        return combined_predictions(data, rows, predictions, candidate, recovered, prior)

    combined, changes = substitute(data.dev, incumbent)
    evaluation = evaluate(data, combined)
    gitksan_report = read_json(GITKSAN_RUN / "report.json")
    recovered_report = read_json(RECOVERY_REPORT)
    for language, grades in evaluation["languages"].items():
        expected = control["languages"][language]
        if language == GITKSAN:
            expected = gitksan_report["metrics"]["unique_morphology"]["languages"][language]
        elif language in RECOVERY_LANGUAGES:
            expected = recovered_report["segmentation_recovery"]["metrics"]["languages"][language]
        if grades != expected:
            raise ValueError(f"The combined policy did not reproduce the audited dev metrics for {language}")
    gitksan_answers = read_json(GITKSAN_RUN / "dev-predictions.json")["answers"]["unique_morphology"]
    gitksan_predictions = project(fixed, positions, gitksan_answers)
    if any(new != old for row, new, old in zip(data.dev, combined, gitksan_predictions, strict=True)
           if row["glottocode"] == GITKSAN):
        raise ValueError("Gitksan predictions differ from the validated experiment")
    report = {"dev_rows": len(data.dev), "changed_dev_words": changes, "control": control, "combined": evaluation,
              "input_sha256": {name: data.manifest[name]["sha256"] for name in ("official_dev", "evaluator", "train")},
              "reference_report_sha256": {str(path.relative_to(ROOT)): sha256(path)
                                          for path in (GITKSAN_RUN / "report.json", RECOVERY_REPORT)}}
    save_json(directory / "dev-report.json", report)
    log(f"existing_set dev macro MER {control['macro_mer']:.6f} -> {evaluation['macro_mer']:.6f}")
    if evaluation["macro_mer"] >= control["macro_mer"]:
        return
    output = package(directory, data, substitute, original_manifest)
    save_json(directory / "manifest.json", {**output, "selected_dev_mer": evaluation["macro_mer"],
                                            "test_template": original_manifest["input"],
                                            "upstream_checkpoint_sha256": original_manifest["checkpoint_sha256"]})
    log(f"Verified {output['rows']} test rows in {directory / 'existing_set_submission.zip'}")


if __name__ == "__main__":
    main()
