"""Evaluate the published PolyGloss Interleaved checkpoint on audited new_set dev."""

import argparse
import json
import math
import re
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import LANGUAGES, ROOT, count_forms, load_data
from scripts.compare_existing_set_hybrids import accent_key, word_positions
from scripts.existing_set_data import corpus_rows, sha256, text_key
from scripts.fetch_mac_weights import REPOSITORIES
from scripts.run_existing_set import log, save_json
from scripts.run_new_set_byt5 import prepare_examples
from scripts.run_new_set_qwen import evaluate, form_key

MODEL, REVISION, CACHE = REPOSITORIES["polygloss"]
WEIGHTS_SHA256 = "1b86a65fa2cb028116f261589d0d889a94b3e7e7274346122bf1306e5e72ca25"
MODEL_DIR = ROOT / "experiments" / CACHE / f"models--{MODEL.replace('/', '--')}"
AUDIT = ROOT / "experiments/polygloss-overlap-audit-20261209.json"
DATA_AUDIT = ROOT / "experiments/new-set-audit-20261209.json"
PAIR = re.compile(r"([^()\s]+)\(([^()]*)\)")
SEGMENT = re.compile(r"\([^()]*\)")
MAX_LENGTH = 1024
BEAMS = 2


def prepare():
    dev, _, training, _, files = load_data()
    data_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in files}
    if data_hashes != json.loads(DATA_AUDIT.read_text())["input_sha256"]:
        raise ValueError("Inputs differ from the new_set data audit")
    audit = json.loads(AUDIT.read_text())
    keys = [(row["glottocode"], text_key(row["transcription"])) for row in dev]
    keys_to_check = set(keys)
    exclude = set()
    for corpus in audit["corpora"].values():
        path = ROOT / corpus["file"]
        if data_hashes[corpus["file"]] != corpus["sha256"]:
            raise ValueError(f"Changed overlap audit input: {path}")
        matches = set()
        for row in corpus_rows(path, ["glottocode", "transcription"]):
            if row["glottocode"] in LANGUAGES:
                key = row["glottocode"], text_key(row["transcription"])
                if key in keys_to_check:
                    matches.add(key)
        if Counter(lang for lang, key in keys if (lang, key) in matches) != corpus["same_code"]["new_dev"]:
            raise ValueError("The exact train overlap differs from the audit")
        exclude.update(matches)

    indices = [i for i, key in enumerate(keys) if key not in exclude]
    rows = [dev[i] for i in indices]
    audited = audit["no_same_code_train_match_dev"]
    by_language = Counter(row["glottocode"] for row in rows)
    if len(rows) != audited["rows"] or by_language != audited["languages"]:
        raise ValueError("The evaluated subset differs from the audit")
    saved = ROOT / audited["source_predictions"]
    if sha256(saved) != audited["predictions_sha256"]:
        raise ValueError("The source control predictions changed")
    controls = {name: [lines[i] for i in indices] for name, lines in json.loads(saved.read_text()).items()}
    scores = {name: evaluate(rows, lines) for name, lines in controls.items()}
    for name, metrics in scores.items():
        if not math.isclose(metrics["macro_mer"], audited["local_control_metrics"][name]["macro_mer"], abs_tol=1e-12):
            raise ValueError(f"Control score differs from the audit: {name}")
    _, lexicon, accent_forms, _ = prepare_examples(training, count_forms(training))
    return rows, indices, controls["improved_lookup"], scores, lexicon, accent_forms, data_hashes


def prompt(row):
    language = row["language"] or "an unknown language"
    metalanguage = row["metalanguage"] or "an unknown language"
    return (
        f"Predict the glosses and morphological segmentation (in parentheses) for the following text in {language}.\n\n"
        f"Text in {language}: {row['transcription']}\n"
        f"Translation in {metalanguage}: {row['translation'] or 'None'}\n\n"
        "Output:\n"
    )


def decode(directory, rows, batch_size, minutes, *, adapter=None):
    import torch
    from transformers import ByT5Tokenizer, T5ForConditionalGeneration

    if (MODEL_DIR / "experiment-ready").read_text().strip() != REVISION:
        raise ValueError("Expected a verified pinned PolyGloss snapshot")
    base = MODEL_DIR / "snapshots" / REVISION
    weights_hash = sha256(base / "model.safetensors")
    if weights_hash != WEIGHTS_SHA256:
        raise ValueError("Cached PolyGloss weights differ from the pinned checkpoint")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is required")
    torch.set_num_threads(2)
    torch.mps.set_per_process_memory_fraction(0.65)
    deadline = time.monotonic() + minutes * 60
    tokenizer = ByT5Tokenizer.from_pretrained(base, local_files_only=True)
    model = T5ForConditionalGeneration.from_pretrained(
        base, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model = model.eval().to("mps")
    prompts = [prompt(row) for row in rows]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i].encode()))
    outputs = [None] * len(rows)
    peak_bytes = torch.mps.driver_allocated_memory()
    with torch.inference_mode():
        for offset in range(0, len(order), batch_size):
            if time.monotonic() >= deadline:
                raise TimeoutError("PolyGloss evaluation exceeded its local time budget")
            batch = order[offset:offset + batch_size]
            encoded = tokenizer([prompts[i] for i in batch], padding=True, return_tensors="pt").to("mps")
            generated = model.generate(**encoded, max_length=MAX_LENGTH, num_beams=BEAMS, do_sample=False).cpu()
            transcripts = tokenizer.batch_decode(generated, skip_special_tokens=True)
            peak_bytes = max(peak_bytes, torch.mps.driver_allocated_memory())
            for i, ids, text in zip(batch, generated.tolist(), transcripts, strict=True):
                outputs[i] = {"raw": text, "completed": tokenizer.eos_token_id in ids[1:]}
            completed = offset + len(batch)
            save_json(directory / "status.json", {"phase": "generation", "completed": completed, "total": len(rows)})
            log(f"PolyGloss dev {completed}/{len(rows)}; peak sampled MPS {peak_bytes / 2**30:.2f} GiB")
    return outputs, weights_hash, peak_bytes / 2**30


def glosses_only(raw):
    return " ".join(SEGMENT.sub("", raw.strip().removeprefix("Output:")).split())


def projected_glosses(source, raw):
    words = raw.strip().removeprefix("Output:").split()
    indices = word_positions(source)
    lexical = [word for word in words if gloss_string_to_word_glosses(glosses_only(word))]
    if len(indices) != len(lexical):
        return {}
    matched = {}
    for i, word in zip(indices, lexical, strict=True):
        pairs = list(PAIR.finditer(word))
        if "".join(pair.group(0) for pair in pairs) != word:
            continue
        segments = [match.group(2) for match in pairs]
        surface = text_key(source[i])
        assembled = text_key("".join(segments))
        without_zero = text_key("".join(segment for segment in segments if segment not in {"0", "∅", "Ø"}))
        if surface and surface in (assembled, without_zero):
            matched[i] = glosses_only(word)
    return matched


def build_variants(rows, outputs, baseline, lexicon, accents):
    counts = {lang: Counter() for lang in LANGUAGES}
    standalone, hybrid = [], []
    for row, out, base in zip(rows, outputs, baseline, strict=True):
        lang = row["glottocode"]
        record = counts[lang]
        source = row["transcription"].split()
        glosses = glosses_only(out["raw"])
        record["eos"] += out["completed"]
        if not gloss_string_to_word_glosses(glosses):
            glosses = row["transcription"]
            record["standalone_empty_fallback"] += 1
        standalone.append(glosses)

        fixed = base.split()
        if len(fixed) != len(source):
            raise ValueError("The frozen lookup changed the number of groups")
        replacements = projected_glosses(source, out["raw"]) if out["completed"] else {}
        for i in word_positions(source):
            if form_key(source[i]) in lexicon[lang] or accent_key(source[i]) in accents[lang]:
                continue
            record["dictionary_misses"] += 1
            if i in replacements:
                fixed[i] = replacements[i]
                record["polygloss_substitutions"] += 1
        hybrid.append(" ".join(fixed))
    return standalone, hybrid, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--minutes", type=int, default=25)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if min(args.batch_size, args.minutes) < 1 or not directory.is_relative_to(ROOT / "experiments"):
        parser.error("Use positive limits and a new directory under experiments")
    directory.mkdir()
    started = time.monotonic()
    rows, indices, lookup, metrics, lexicon, accents, data_hashes = prepare()
    log(f"Verified {len(rows)} dev rows and both frozen controls")
    outputs, digest, peak = decode(directory, rows, args.batch_size, args.minutes)
    save_json(directory / "raw-dev-outputs.json", outputs)
    standalone, hybrid, counts = build_variants(rows, outputs, lookup, lexicon, accents)
    metrics["polygloss"] = evaluate(rows, standalone)
    metrics["lookup_plus_polygloss"] = evaluate(rows, hybrid)
    save_json(directory / "dev-predictions.json", [{"dev_index": index, "glottocode": row["glottocode"], "id": row["id"],
                                                  "polygloss": found, "lookup_plus_polygloss": mixed}
                                                 for index, row, found, mixed in zip(indices, rows, standalone, hybrid, strict=True)])
    save_json(directory / "report.json", {"track": "new_set", "split": "dev", "model": MODEL, "revision": REVISION,
                                          "weights_sha256": digest, "rows": len(rows), "num_beams": BEAMS,
                                          "max_decoder_length": MAX_LENGTH, "dtype": "bfloat16", "device": "mps",
                                          "batch_size": args.batch_size, "elapsed_seconds": time.monotonic() - started,
                                          "sampled_peak_mps_driver_gib": peak, "input_sha256": data_hashes,
                                          "overlap_audit_sha256": sha256(AUDIT),
                                          "versions": {name: version(name) for name in ("torch", "transformers", "glossing")},
                                          "metrics": metrics, "generation": counts})
    save_json(directory / "status.json", {"phase": "completed", "rows": len(rows)})
    for name, values in metrics.items():
        log(f"{name}: macro MER {values['macro_mer']:.6f}")


if __name__ == "__main__":
    main()
