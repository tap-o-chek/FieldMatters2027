"""Compare the published GlossLM with frozen controls on the two official dev sets."""

import argparse
import time
from dataclasses import replace
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.adapt_word_existing_set import expanded_words
from scripts.audit_glosslm_weights import TRAIN_SHA256
from scripts.compare_sigmorphon_2023 import recover_forms
from scripts.evaluate_gitksan_morphology import aligned_analyses, lexicon, proposals
from scripts.evaluate_polygloss_new_set import prepare as prepare_new
from scripts.existing_set_data import evaluate as evaluate_existing
from scripts.existing_set_data import sha256, text_key
from scripts.export_existing_set_combined import combined_predictions
from scripts.fetch_mac_weights import GLOSSLM_WEIGHT_SHA256, REPOSITORIES
from scripts.mac_decode_ablation import ROOT, load_dev, read_json
from scripts.refine_existing_set import project
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_qwen import evaluate as evaluate_new

EXPERIMENTS = ROOT / "experiments"
EXISTING_CONTROL = EXPERIMENTS / "existing-set-combined-20261210/dev-report.json"
NEW_CONTROL = EXPERIMENTS / "polygloss-new-set-20261209"
AUDIT = EXPERIMENTS / "glosslm-provenance-20261210-row-indices.json"
MODEL, REVISION, CACHE = REPOSITORIES["glosslm"]
MODEL_DIR = EXPERIMENTS / CACHE / f"models--{MODEL.replace('/', '--')}"
BEAMS = 2
MAX_LENGTH = 1024


def existing_control():
    data, fixed, unknown, baseline, _, _, _ = load_dev()
    reference = read_json(EXISTING_CONTROL)
    input_hashes = {name: data.manifest[name]["sha256"] for name in reference["input_sha256"]}
    if input_hashes != reference["input_sha256"]:
        raise ValueError("Existing-set inputs differ from the frozen report")
    incumbent = project(fixed, [item[1] for item in unknown], baseline)
    _, prior, _ = expanded_words(data)
    recovered, _ = recover_forms(data)
    morphology = lexicon(aligned_analyses(data)[0])

    @lru_cache(maxsize=None)
    def candidate(word):
        options = proposals(word, *morphology)
        return options[0].gloss if len(options) == 1 else None

    predictions, changes = combined_predictions(data, data.dev, incumbent, candidate, recovered, prior)
    if (len(data.dev) != reference["dev_rows"] or changes != reference["changed_dev_words"]
            or evaluate_existing(data, predictions) != reference["combined"]):
        raise ValueError("The latest existing-set ensemble did not reproduce")
    return data, predictions


def new_controls():
    rows, indices, _, _, _, _, hashes = prepare_new()
    predictions = read_json(NEW_CONTROL / "dev-predictions.json")
    report = read_json(NEW_CONTROL / "report.json")
    key = [(index, row["glottocode"], row["id"]) for index, row in zip(indices, rows, strict=True)]
    if key != [(row["dev_index"], row["glottocode"], row["id"]) for row in predictions] or len(rows) != 161:
        raise ValueError("Expected the exact 161 rows in the frozen PolyGloss run")
    if hashes != report["input_sha256"]:
        raise ValueError("New-set inputs differ from the frozen PolyGloss report")
    controls = {name: [row[name] for row in predictions] for name in ("polygloss", "lookup_plus_polygloss")}
    if any(evaluate_new(rows, values) != report["metrics"][name] for name, values in controls.items()):
        raise ValueError("The archived PolyGloss scores did not reproduce")
    return rows, indices, controls, hashes


def input_hashes(data, new_hashes):
    names = ("official_dev", "official_test", "evaluator", "train", "dev", "test")
    return {**new_hashes, **{data.manifest[name]["path"]: data.manifest[name]["sha256"] for name in names}}


def audited_exclusion(data, new_indices, hashes):
    report = read_json(AUDIT)
    train = report["published_train"]
    if (report["model"]["id"], report["model"]["revision"], train["sha256"]) != (MODEL, REVISION, TRAIN_SHA256):
        raise ValueError("The train audit does not describe the requested checkpoint")
    for path, digest in report["official_input_sha256"].items():
        if path in hashes and hashes[path] != digest:
            raise ValueError(f"Official input changed after the overlap audit: {path}")
    existing, new = (train["overlap"][split] for split in ("existing_dev", "new_dev"))
    if existing["rows"] != len(data.dev) or existing["same_code_indices"] or existing["other_code_only"] != 1:
        raise ValueError("Expected exactly one cross-code match in existing-set dev")
    blocked = set(new["same_code_indices"]) | {row["evaluation_index"] for row in new["other_code_details"]}
    if blocked & set(new_indices) or sorted(set(range(new["rows"])) - blocked) != new_indices:
        raise ValueError("The selected new-set rows differ from the no-match GlossLM rows")
    match, = existing["other_code_details"]
    row = data.dev[match["evaluation_index"]]
    if row["glottocode"] != match["evaluation_code"] or len(text_key(row["transcription"])) != match["normalized_characters"]:
        raise ValueError("The cross-code match no longer identifies the same dev row")
    return {**match, "id": row["id"]}


def prompt(row):
    language = row["language"]
    parts = [f"Provide the glosses for the following transcription in {language}.", "",
             f"Transcription in {language}: {row['transcription']}", "Transcription segmented: False"]
    if translation := row["translation"].strip():
        parts.append(f"Translation in {row['metalanguage']}: {translation}")
    return "\n".join([*parts, "", "Glosses:", ""])


def decode(directory, rows, batch_size, minutes):
    import torch
    from transformers import ByT5Tokenizer, T5ForConditionalGeneration

    base = MODEL_DIR / "snapshots" / REVISION
    if (MODEL_DIR / "experiment-ready").read_text().strip() != REVISION:
        raise ValueError("Expected the verified GlossLM revision")
    digest = sha256(base / "model.safetensors")
    if digest != GLOSSLM_WEIGHT_SHA256:
        raise ValueError("GlossLM weight checksum differs from the pinned public checkpoint")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is required")
    torch.set_num_threads(2)
    torch.mps.set_per_process_memory_fraction(0.30)
    deadline = time.monotonic() + minutes * 60
    tokenizer = ByT5Tokenizer.from_pretrained(base, local_files_only=True)
    model = T5ForConditionalGeneration.from_pretrained(
        base, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
    ).eval().to("mps")
    if max(tokenizer.get_vocab().values()) >= model.config.vocab_size or tokenizer.eos_token_id != model.config.eos_token_id:
        raise ValueError("GlossLM tokenizer and checkpoint configuration are incompatible")
    prompts = [prompt(row) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i].encode()))
    outputs = [None] * len(rows)
    peak = torch.mps.driver_allocated_memory()
    with torch.inference_mode():
        for offset in range(0, len(order), batch_size):
            if time.monotonic() >= deadline:
                raise TimeoutError("GlossLM exceeded its local time budget")
            batch = order[offset:offset + batch_size]
            encoded = tokenizer([prompts[i] for i in batch], padding=True, return_tensors="pt").to("mps")
            generated = model.generate(**encoded, do_sample=False, num_beams=BEAMS, max_length=MAX_LENGTH).cpu()
            peak = max(peak, torch.mps.driver_allocated_memory())
            for i, ids, raw in zip(batch, generated.tolist(), tokenizer.batch_decode(generated, skip_special_tokens=True), strict=True):
                glosses = " ".join(raw.strip().removeprefix("Glosses:").split())
                fallback = not gloss_string_to_word_glosses(glosses)
                outputs[i] = {"raw": raw, "glosslm": rows[i]["transcription"].strip() if fallback else glosses,
                              "eos": tokenizer.eos_token_id in ids[1:], "empty_fallback": fallback}
            completed = offset + len(batch)
            save_json(directory / "status.json", {"phase": "generation", "completed": completed, "total": len(rows)})
            if offset == 0 or (offset // batch_size + 1) % 6 == 0 or completed == len(rows):
                log(f"GlossLM dev {completed}/{len(rows)}; peak sampled MPS {peak / 2**30:.2f} GiB")
    return outputs, peak / 2**30


def prediction_rows(rows, indices, outputs, controls):
    return [{"dev_index": i, "glottocode": row["glottocode"], "id": row["id"], **out,
             **{name: predictions[j] for name, predictions in controls.items()}}
            for j, (i, row, out) in enumerate(zip(indices, rows, outputs, strict=True))]


def metrics(existing_data, new_rows, existing_records, new_records, excluded):
    existing_names = ("glosslm", "combined_ensemble")
    new_names = ("glosslm", "polygloss", "lookup_plus_polygloss")
    keep = [j for j, row in enumerate(existing_records) if row["dev_index"] != excluded["evaluation_index"]]
    filtered = replace(existing_data, dev=[existing_data.dev[j] for j in keep])
    return {
        "existing_set": {"rows": len(existing_records), "metrics": {
            name: evaluate_existing(existing_data, [row[name] for row in existing_records]) for name in existing_names}},
        "existing_set_without_cross_code_match": {"rows": len(keep), "excluded": excluded, "metrics": {
            name: evaluate_existing(filtered, [existing_records[j][name] for j in keep]) for name in existing_names}},
        "new_set": {"rows": len(new_records), "metrics": {
            name: evaluate_new(new_rows, [row[name] for row in new_records]) for name in new_names}},
    }


def generation_stats(records):
    return {"rows": len(records), "eos": sum(row["eos"] for row in records),
            "empty_fallbacks": sum(row["empty_fallback"] for row in records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--minutes", type=int, default=25)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if min(args.batch_size, args.minutes) < 1 or directory == EXPERIMENTS or not directory.is_relative_to(EXPERIMENTS):
        parser.error("Use positive limits and a new directory under experiments")
    directory.mkdir()
    started = time.monotonic()
    data, ensemble = existing_control()
    rows, indices, controls, new_hashes = new_controls()
    hashes = input_hashes(data, new_hashes)
    excluded = audited_exclusion(data, indices, hashes)
    log(f"Verified existing-set dev ({len(data.dev)} rows), new-set dev ({len(rows)} rows) and frozen controls")
    outputs, peak = decode(directory, data.dev + rows, args.batch_size, args.minutes)
    cut = len(data.dev)
    existing_records = prediction_rows(data.dev, range(cut), outputs[:cut], {"combined_ensemble": ensemble})
    new_records = prediction_rows(rows, indices, outputs[cut:], controls)
    predictions = directory / "dev-predictions.json"
    save_json(predictions, {"existing_set": existing_records, "new_set": new_records})
    report = metrics(data, rows, existing_records, new_records, excluded)
    references = (AUDIT, EXISTING_CONTROL, NEW_CONTROL / "report.json", NEW_CONTROL / "dev-predictions.json")
    save_json(directory / "report.json", {"split": "dev", "model": MODEL, "revision": REVISION,
                                          "weights_sha256": GLOSSLM_WEIGHT_SHA256, "predictions_sha256": sha256(predictions),
                                          "input_sha256": hashes,
                                          "references_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in references},
                                          "generation": {"device": "mps", "dtype": "bfloat16", "beams": BEAMS,
                                                         "max_decoder_length": MAX_LENGTH, "batch_size": args.batch_size,
                                                         "sampled_peak_mps_driver_gib": peak,
                                                         "existing_set": generation_stats(existing_records),
                                                         "new_set": generation_stats(new_records)},
                                          "versions": {name: version(name) for name in ("torch", "transformers", "glossing")},
                                          "elapsed_seconds": time.monotonic() - started, **report})
    save_json(directory / "status.json", {"phase": "completed", "rows": len(outputs)})
    for split, result in report.items():
        log(f"{split} ({result['rows']}): " + ", ".join(
            f"{name}={value['macro_mer']:.6f}" for name, value in result["metrics"].items()))


if __name__ == "__main__":
    main()
