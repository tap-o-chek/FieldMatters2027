#!/usr/bin/env python3
"""Evaluate word-level ByT5 combinations on the official existing_set dev split."""

import argparse
import fcntl
import gc
import json
import os
import signal
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

import scripts.run_existing_set as core
from scripts.compare_existing_set_hybrids import accent_key, accent_lexicon
from scripts.existing_set_data import MAX_INPUT, evaluate, known, prepare, sha256, word_prompt

CHECKPOINTS = {"primary": "word-lookup.pt", "context": "context-target.pt"}
POLICIES = ("primary", "context", "accent_primary", "primary_then_context", "consensus")


def requests(data, rows):
    positions, originals, prompts, accents, base = [], [], [], [], []
    folded = {lang: accent_lexicon(words) for lang, words in data.lexicon.items()}
    for i, row in enumerate(rows):
        src = row["transcription"].split()
        lexicon = data.lexicon[row["glottocode"]]
        groups = []
        for j, token in enumerate(src):
            glossary = known(lexicon, token)
            groups.append(glossary or token)
            if glossary is None:
                positions.append((i, j))
                originals.append(token)
                prompts.append(word_prompt(row, " ".join(src[:j]), token, " ".join(src[j + 1:])))
                accents.append(folded[row["glottocode"]].get(accent_key(token)))
        base.append(groups)
    return positions, originals, prompts, accents, base


def project(base, positions, words):
    rows = [row.copy() for row in base]
    for (i, j), word in zip(positions, words, strict=True):
        rows[i][j] = word
    return [" ".join(row) for row in rows]


def choices(originals, accents, primary, context, pools, scores):
    consensus = [
        max(pool, key=lambda word: (scores["primary"][i][word] + scores["context"][i][word],
                                    word == primary[i], word == context[i]))
        for i, pool in enumerate(pools)
    ]
    outputs = {
        "primary": [p or src for p, src in zip(primary, originals, strict=True)],
        "context": [c or src for c, src in zip(context, originals, strict=True)],
        "accent_primary": [a or p or src for a, p, src in zip(accents, primary, originals, strict=True)],
        "primary_then_context": [p or c or src for p, c, src in zip(primary, context, originals, strict=True)],
        "consensus": consensus,
    }
    return outputs


class Inference:
    def __init__(self, path, device, gpu, base):
        import torch
        from transformers import ByT5Tokenizer, T5ForConditionalGeneration

        self.path = path
        self.torch = torch
        self.device = device
        self.base = base
        self.model_class = T5ForConditionalGeneration
        self.tokenizer = ByT5Tokenizer.from_pretrained(base, local_files_only=True)
        self.next_check = 0
        torch.set_num_threads(2)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        if gpu is not None:
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
                raise core.SafeStop("Expected one visible CUDA BF16 device")
            torch.cuda.set_per_process_memory_fraction(core.MAX_GPU_GIB * 1024 / gpu["total_mib"])
            torch.set_float32_matmul_precision("high")

    def guard(self):
        if core.STOP:
            raise core.SafeStop("Stop requested")
        if time.monotonic() >= self.next_check:
            core.limits()
            if self.device == "cuda":
                core.check_resources(during_run=True)
            self.next_check = time.monotonic() + 30

    def model(self, checkpoint):
        self.guard()
        model = self.model_class.from_pretrained(self.base, local_files_only=True)
        state = self.torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
        model.load_state_dict(state["model"])
        del state
        return model.eval().to(self.device)

    def precision(self):
        if self.device == "cuda":
            return self.torch.autocast("cuda", dtype=self.torch.bfloat16)
        return nullcontext()

    def encode(self, prompts):
        return self.tokenizer(prompts, padding=True, truncation=True, max_length=MAX_INPUT,
                              return_tensors="pt").to(self.device)

    def batches(self, phase, prompts, size):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i].encode()))
        for offset in range(0, len(order), size):
            self.guard()
            if offset % 128 == 0:
                core.save_json(self.path / "status.json", {"state": phase, "device": self.device,
                               "pid": os.getpid(), "records": offset, "total": len(order), "updated": core.utc_now()})
                core.log(f"{phase}: {offset}/{len(order)}")
            yield order[offset:offset + size]

    def generate(self, model, prompts, phase):
        from glossing.igt import gloss_string_to_word_glosses

        output = [None] * len(prompts)
        eos = self.tokenizer.eos_token_id
        with self.torch.inference_mode(), self.precision():
            for batch in self.batches(phase, prompts, 16 if self.device == "cuda" else 12):
                encoded = self.encode([prompts[i] for i in batch])
                ids = model.generate(**encoded, max_new_tokens=96, do_sample=False, num_beams=1)
                texts = self.tokenizer.batch_decode(ids, skip_special_tokens=True)
                for i, row, text in zip(batch, ids.tolist(), texts, strict=True):
                    text = text.strip()
                    if eos in row[1:] and len(text.split()) == 1 and gloss_string_to_word_glosses(text):
                        output[i] = text
        return output

    def score(self, model, prompts, pools, phase):
        import torch.nn.functional as func
        from transformers.modeling_outputs import BaseModelOutput

        torch = self.torch
        scores = [{} for _ in prompts]
        with torch.inference_mode(), self.precision():
            for batch in self.batches(phase, prompts, 8):
                encoded = self.encode([prompts[i] for i in batch])
                hidden = model.get_encoder()(**encoded, return_dict=True).last_hidden_state
                owners, labels = [], []
                for j, i in enumerate(batch):
                    owners.extend([j] * len(pools[i]))
                    labels.extend(pools[i])
                indices = torch.tensor(owners, device=self.device)
                tokens = self.tokenizer(text_target=labels, padding=True, return_tensors="pt").to(self.device)
                targets = tokens.input_ids.masked_fill(tokens.attention_mask == 0, -100)
                logits = model(
                    encoder_outputs=BaseModelOutput(last_hidden_state=hidden.index_select(0, indices)),
                    attention_mask=encoded.attention_mask.index_select(0, indices),
                    decoder_input_ids=model.prepare_decoder_input_ids_from_labels(targets),
                    use_cache=False,
                ).logits.float()
                loss = func.cross_entropy(logits.transpose(1, 2), targets, reduction="none", ignore_index=-100)
                ll = (-loss.sum(dim=1) / tokens.attention_mask.sum(dim=1)).tolist()
                for j, word, score in zip(owners, labels, ll, strict=True):
                    scores[batch[j]][word] = score
        return scores

    def clean(self):
        gc.collect()
        if self.device == "cuda":
            self.torch.cuda.empty_cache()

    def compare(self, configs, prompts, originals, accents):
        generations = {}
        for name, checkpoint in configs.items():
            model = self.model(checkpoint)
            generations[name] = self.generate(model, prompts, f"decode_{name}")
            del model
            self.clean()
        pools = [
            list(dict.fromkeys(word for word in (src, accent, p, c) if word))
            for src, accent, p, c in zip(originals, accents, generations["primary"], generations["context"], strict=True)
        ]
        scores = {}
        for name, checkpoint in configs.items():
            model = self.model(checkpoint)
            scores[name] = self.score(model, prompts, pools, f"score_{name}")
            del model
            self.clean()
        return choices(originals, accents, generations["primary"], generations["context"], pools, scores), scores


def configure(path, requested):
    base = core.offline_model()
    gpu = None
    if requested != "cpu":
        try:
            gpu = core.check_resources()
        except core.SafeStop:
            if requested == "cuda":
                raise
    device = "cuda" if gpu is not None else "cpu"
    core.limits()
    temporary = path / "tmp"
    cache = path / "cache"
    for directory in (temporary, cache):
        directory.mkdir(exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu["uuid"] if gpu else "", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2",
                      TMPDIR=str(temporary), HF_HOME=str(cache), HF_HUB_CACHE=str(cache),
                      HUGGINGFACE_HUB_CACHE=str(cache), TRANSFORMERS_CACHE=str(cache), TORCH_HOME=str(cache),
                      XDG_CACHE_HOME=str(cache), CUDA_CACHE_PATH=str(cache), TRITON_CACHE_DIR=str(cache))
    return device, gpu, base


def compare(path, source, device):
    configurations = {name: source / filename for name, filename in CHECKPOINTS.items()}
    data = prepare(core.ROOT, broad_limit=1, seed=core.SEED)
    previous = json.loads((source / "data.json").read_text())
    if not all(data.manifest[name] == previous[name] for name in ("official_dev", "evaluator", "train", "dev", "test")):
        raise ValueError("Input files differ from the checkpoint audit")
    backend, gpu, base = configure(path, device)
    core.log(f"Device {backend}, CPU threads 2")
    inf = Inference(path, backend, gpu, base)
    positions, originals, prompts, accents, tokens = requests(data, data.dev)
    predictions, scores = inf.compare(configurations, prompts, originals, accents)
    metrics = {}
    for name in POLICIES:
        output = project(tokens, positions, predictions[name])
        metrics[name] = evaluate(data, output)
        core.log(f"{name} dev macro MER: {metrics[name]['macro_mer']:.6f}")
    report = {
        "source": str(source.relative_to(core.ROOT)), "device": backend, "rows": len(data.dev),
        "words": len(positions), "metrics": metrics,
        "checkpoint_sha256": {name: sha256(checkpoint) for name, checkpoint in configurations.items()},
        "data": {name: data.manifest[name]["sha256"] for name in ("official_dev", "evaluator", "train", "dev", "test")},
        "best": min(metrics, key=lambda name: metrics[name]["macro_mer"]),
        "score": "sum of mean per-byte log probabilities from the two checkpoints including EOS",
    }
    # Record dev choices without the reference glosses.
    core.save_json(path / "dev-word-choices.json", {
        "positions": positions, "outputs": predictions, "scores": scores,
    })
    core.save_json(path / "refine-dev.json", report)
    core.save_json(path / "status.json", {"state": "completed", "device": backend, "pid": os.getpid(),
                                         "updated": core.utc_now(), "best": report["best"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    os.chdir(core.ROOT)
    source = args.source.resolve()
    exp_root = (core.ROOT / "experiments").resolve()
    if source.parent != exp_root or not exp_root.is_relative_to(core.ROOT):
        parser.error("Source must be one of this project's experiment directories")
    signal.signal(signal.SIGTERM, core.stop_requested)
    signal.signal(signal.SIGINT, core.stop_requested)
    with (core.ROOT / ".existing-set-a100.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = exp_root / f"existing-set-refine-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
        path.mkdir(exist_ok=False)
        core.log(f"Run folder {path}")
        try:
            compare(path, source, args.device)
        except BaseException as error:
            core.save_json(path / "status.json", {
                "state": "stopped" if isinstance(error, core.SafeStop) else "failed", "reason": str(error),
                "pid": os.getpid(), "updated": core.utc_now(),
            })
            raise


if __name__ == "__main__":
    main()
