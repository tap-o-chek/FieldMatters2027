#!/usr/bin/env python3
"""Train and compare the expanded word model in a separate, capped A100 process."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import scripts.run_existing_set as core
from scripts.adapt_word_existing_set import expanded_words, experiment_dir, lexical_backoff
from scripts.existing_set_data import evaluate, prepare, sha256
from scripts.refine_existing_set import Inference, choices, project, requests

SHARED_GPU_CAP = 10
SHARED_START_FREE = 32 * 1024


def parse_pmon(output):
    samples = {}
    lines = output.splitlines()
    if not any(line.startswith("#") and "pid" in line and "sm" in line for line in lines):
        raise ValueError("Per-process GPU utilization is unavailable")
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        columns = line.split()
        if len(columns) < 5 or columns[0] != "0":
            raise ValueError("Unexpected GPU process sample")
        if columns[1] == "-":
            continue
        pid = int(columns[1])
        activity = [0 if value == "-" else int(value) for value in columns[3:5]]
        samples[pid] = max(samples.get(pid, 0), *activity)
    return samples


def processes(samples=1):
    result = subprocess.check_output(
        ["nvidia-smi", "pmon", "-s", "u", "-d", "1", "-c", str(samples)], text=True, timeout=10,
    )
    return parse_pmon(result)


class DeviceWatch:
    def __init__(self, foreign):
        self.foreign = set(foreign)
        self.own = {os.getpid()}
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("NSpid:"):
                self.own.update(map(int, line.split()[1:]))
        self.finished = threading.Event()
        self.reason = None
        self.thread = threading.Thread(target=self.monitor, daemon=True)

    def monitor(self):
        while not self.finished.is_set():
            try:
                samples = processes()
                foreign = {pid: use for pid, use in samples.items() if pid not in self.own}
                if any(pid not in self.foreign or use > 0 for pid, use in foreign.items()):
                    raise core.SafeStop(f"Another GPU process started or became active: {foreign}")
                gpu = core.gpu_info()
                if gpu["free_mib"] < 18 * 1024 or gpu["temp_c"] >= 82:
                    raise core.SafeStop("GPU memory reserve or temperature reached the existing stop limit")
            except (core.SafeStop, subprocess.SubprocessError, OSError, ValueError) as error:
                self.reason = str(error)
                core.stop_requested()
                return
            self.finished.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.finished.set()
        self.thread.join(timeout=12)


def preflight():
    core.limits()
    gpu = core.gpu_info()
    if gpu["free_mib"] < SHARED_START_FREE or gpu["temp_c"] >= 80 or gpu["percent_busy"] > 5:
        raise core.SafeStop("Insufficient headroom or active GPU work for this capped run")
    foreign = processes(samples=3)
    if any(foreign.values()):
        raise core.SafeStop("Another GPU process is executing work")
    return gpu, foreign


def configure(path, gpu):
    base = core.offline_model()
    for name in ("cache", "tmp"):
        (path / name).mkdir(exist_ok=True)
    cache = str(path / "cache")
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu["uuid"], HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                      MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2",
                      TMPDIR=str(path / "tmp"), HF_HOME=cache, HF_HUB_CACHE=cache, HUGGINGFACE_HUB_CACHE=cache,
                      TRANSFORMERS_CACHE=cache, XDG_CACHE_HOME=cache, TORCH_HOME=cache, CUDA_CACHE_PATH=cache,
                      TRITON_CACHE_DIR=cache)
    core.MAX_GPU_GIB = SHARED_GPU_CAP
    return base


def compare(inf, data, additions, checkpoints):
    positions, originals, prompts, accents, rows = requests(data, data.dev)
    decoded = {}
    for name, checkpoint in checkpoints.items():
        model = inf.model(checkpoint)
        decoded[name] = inf.generate(model, prompts, f"decode_{name}")
        del model
        inf.clean()
    alternatives = {
        name: [
            list(dict.fromkeys(word for word in (src, accent, prediction, other) if word))
            for src, accent, prediction, other in zip(
                originals, accents, decoded[name], decoded["context"], strict=True)
        ]
        for name in ("primary", "adapted")
    }
    context_pools = [list(dict.fromkeys([*a, *b])) for a, b in zip(
        alternatives["primary"], alternatives["adapted"], strict=True)]
    scores = {}
    for name, checkpoint in checkpoints.items():
        model = inf.model(checkpoint)
        requested = context_pools if name == "context" else alternatives[name]
        scores[name] = inf.score(model, prompts, requested, f"score_{name}")
        del model
        inf.clean()
    consensus = {}
    for name in ("primary", "adapted"):
        results = choices(originals, accents, decoded[name], decoded["context"], alternatives[name],
                          {"primary": scores[name], "context": scores["context"]})
        consensus[name] = results["consensus"]
    recorded = {"positions": positions, "outputs": consensus}
    expanded = lexical_backoff(data, {"positions": [list(p) for p in positions], "outputs": consensus}, additions)
    single = {
        name: evaluate(data, project(rows, positions, [
            prediction or src for prediction, src in zip(decoded[name], originals, strict=True)]))
        for name in ("primary", "adapted")
    }
    return expanded["metrics"], single, recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original completed A100 run")
    args = parser.parse_args()
    os.chdir(core.ROOT)
    root = (core.ROOT / "experiments").resolve()
    if not root.is_relative_to(core.ROOT):
        parser.error("Experiment directories must stay inside this project")
    source = experiment_dir(args.source, root)
    signal.signal(signal.SIGTERM, core.stop_requested)
    signal.signal(signal.SIGINT, core.stop_requested)
    with (core.ROOT / ".existing-set-a100.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu, foreign = preflight()
        args_run = SimpleNamespace(resume=None, hours=2, micro_batch=2, broad_limit=1, smoke_only=False)
        run = core.Run(args_run)
        core.log(f"Run folder {run.path}")
        base = configure(run.path, gpu)
        run.settings.update(max_gpu_gib=SHARED_GPU_CAP, initial_gpu=gpu, steps=1500, learning_rate=1.5e-5,
                            source=str(source.relative_to(core.ROOT)))
        core.save_json(run.path / "settings.json", run.settings)
        run.status("preparing")
        watch = DeviceWatch(foreign)
        try:
            with watch:
                data = prepare(core.ROOT, broad_limit=1, seed=core.SEED)
                audit = json.loads((source / "data.json").read_text())
                for name in ("official_dev", "evaluator", "train", "dev", "test"):
                    if data.manifest[name] != audit[name]:
                        raise ValueError(f"Input changed since the original audit: {name}")
                extra, forms, counts = expanded_words(data)
                core.log(f"Train word pairs {len(data.word)} + {len(extra)}, by language {counts}")
                trainer = core.Trainer(run, data, base, gpu)
                original = source / "word-lookup.pt"
                model, details = trainer.train("word-expanded", data.word + extra, 1500, 75 * 60,
                                               initialize=original, learning_rate=1.5e-5)
                run.guard()
                del model
                core.cleanup(trainer.torch)
                inf = Inference(run.path, "cuda", gpu, base)
                checkpoints = {"primary": original, "context": source / "context-target.pt",
                               "adapted": run.path / "word-expanded.pt"}
                run.status("evaluating")
                metrics, individual, raw = compare(inf, data, forms, checkpoints)
                run.guard()
                result = {
                    "device": "cuda", "rows": len(data.dev), "examples_added": len(extra),
                    "training": details, "system": metrics, "individual": individual,
                    "data": {name: data.manifest[name]["sha256"] for name in ("official_dev", "evaluator", "train", "dev", "test")},
                    "checkpoint_sha256": {name: sha256(path) for name, path in checkpoints.items()},
                }
                core.save_json(run.path / "word-adaptation-dev.json", result)
                core.save_json(run.path / "dev-consensus-choices.json", raw)
                best = min(metrics, key=lambda name: metrics[name]["macro_mer"])
                run.status("completed", best=best, macro_mer=metrics[best]["macro_mer"])
                core.log(json.dumps({name: score["macro_mer"] for name, score in metrics.items()}))
        except BaseException as error:
            reason = watch.reason or str(error)
            state = "stopped" if isinstance(error, core.SafeStop) or watch.reason else "failed"
            run.status(state, reason=reason)
            if state == "stopped":
                core.log(reason)
                return 2
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
