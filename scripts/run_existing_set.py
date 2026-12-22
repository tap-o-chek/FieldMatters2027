#!/usr/bin/env python3
"""Train and compare existing_set models on one A100, with a wall-clock budget."""

import argparse
import fcntl
import gc
import json
import math
import os
import random
import resource
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from scripts.existing_set_data import (
    MAX_INPUT, evaluate, known, lookup, prepare, sentence_prompt, sha256, word_prompt,
)

ROOT = Path(__file__).resolve().parent
if ROOT.name == "scripts":
    ROOT = ROOT.parent
REVISION = "68377bdc18a2ffec8a0533fef03b1c513a4dd49d"
SEED = 2027
GIB = 2**30
RESERVE = 5 * 60
HOUR = 60 * 60
MAX_GPU_GIB = 40
STOP = False


class SafeStop(RuntimeError):
    """Stop cleanly because the available resources or runtime changed."""


def stop_requested(*_):
    global STOP
    STOP = True


def utc_now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def save_json(path, value):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def log(message):
    print(f"{utc_now()} {message}", flush=True)


def limits():
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    cgroup = Path("/sys/fs/cgroup")
    if (cgroup / "memory.max").is_file() and (cap := (cgroup / "memory.max").read_text().strip()) != "max":
        stats = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
        current = int((cgroup / "memory.current").read_text())
        available = min(available, int(cap) - current + int(stats.get("inactive_file", 0)))
    if available < 16 * GIB:
        raise SafeStop(f"Available system RAM below 16 GiB: {available / GIB:.1f} GiB")
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 8 * GIB:
        raise SafeStop("Training process reached an 8 GiB peak host RSS")
    if shutil.disk_usage(ROOT).free < 40 * GIB:
        raise SafeStop("Project volume has less than 40 GiB available")


def gpu_info():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.free,temperature.gpu,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=12,
    ).strip().splitlines()
    if len(result) != 1:
        raise SafeStop("This command expects exactly one visible NVIDIA GPU")
    uuid, name, total, free, temp, load = (x.strip() for x in result[0].split(","))
    if "A100" not in name or int(total) < 79000:
        raise SafeStop("Expected one A100 80 GB")
    return {"uuid": uuid, "name": name, "total_mib": int(total), "free_mib": int(free),
            "temp_c": int(temp), "percent_busy": int(load)}


def check_resources(during_run=False):
    limits()
    gpu = gpu_info()
    if during_run:
        if gpu["free_mib"] < 18 * 1024 or gpu["temp_c"] >= 82:
            raise SafeStop(f"GPU reserve below 18 GiB or temperature at least 82 C: {gpu}")
    elif gpu["free_mib"] < 55 * 1024 or gpu["temp_c"] >= 80 or gpu["percent_busy"] > 15:
        raise SafeStop(f"GPU preflight found insufficient headroom or active work: {gpu}")
    return gpu


def offline_model():
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.environ.get("HF_HOME", cache / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub")))
    path = hub / "models--google--byt5-small" / "snapshots" / REVISION
    for file_name in ("config.json", "tokenizer_config.json", "pytorch_model.bin"):
        if not (path / file_name).is_file():
            raise FileNotFoundError(f"Required cached file: {path / file_name}")
    return path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=8.5, help="Wall time, at most nine hours")
    parser.add_argument("--micro-batch", type=int, choices=(2, 4, 8), default=8)
    parser.add_argument("--broad-limit", type=int, default=60_000)
    parser.add_argument("--resume", type=Path, help="Existing project run directory; retains its original deadline")
    parser.add_argument("--audit", action="store_true", help="Verify data and reproduce lookup on CPU only")
    parser.add_argument("--smoke-only", action="store_true", help="Run only the CUDA memorization check")
    args = parser.parse_args()
    if not math.isfinite(args.hours) or not 0.25 <= args.hours <= 9:
        parser.error("--hours must be between 0.25 and 9")
    if not 1 <= args.broad_limit <= 100_000:
        parser.error("--broad-limit must be between 1 and 100000")
    return args


class Run:
    def __init__(self, args):
        self.args = args
        self.path = args.resume or Path("experiments") / f"existing-set-a100-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
        self.path = self.path.resolve()
        if self.path.parent != ROOT / "experiments":
            raise ValueError("The run directory must be directly under this project's experiments/")
        settings_path = self.path / "settings.json"
        if args.resume:
            self.settings = json.loads(settings_path.read_text())
            for name in ("micro_batch", "broad_limit", "smoke_only"):
                if getattr(args, name) != self.settings[name]:
                    raise ValueError(f"Resume requires the original {name}")
        else:
            self.path.mkdir(parents=True, exist_ok=False)
            self.settings = {"start": time.time(), "hours": args.hours, "micro_batch": args.micro_batch,
                             "broad_limit": args.broad_limit, "smoke_only": args.smoke_only,
                             "seed": SEED, "base_revision": REVISION, "max_gpu_gib": MAX_GPU_GIB}
            save_json(settings_path, self.settings)
        self.deadline = time.monotonic() + self.settings["start"] + self.settings["hours"] * HOUR - time.time()
        self.next_safety_check = 0

    def status(self, state, **details):
        save_json(self.path / "status.json", {"state": state, "updated": utc_now(), "pid": os.getpid(),
                                             "run": self.path.name, **details})

    def guard(self, deadline=None):
        if STOP or time.monotonic() >= min(self.deadline, deadline or self.deadline):
            raise SafeStop("Wall time elapsed or stop requested")
        if time.monotonic() >= self.next_safety_check:
            check_resources(during_run=True)
            self.next_safety_check = time.monotonic() + 30


class Trainer:
    def __init__(self, run, data, base_path, gpu):
        import torch
        from transformers import ByT5Tokenizer, T5ForConditionalGeneration

        self.torch = torch
        self.run = run
        self.data = data
        self.fallback = lookup(data)
        self.base_path = base_path
        self.model_class = T5ForConditionalGeneration
        self.tokenizer = ByT5Tokenizer.from_pretrained(base_path, local_files_only=True)
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise SafeStop("CUDA BF16 and one visible device are required")
        torch.cuda.set_per_process_memory_fraction(MAX_GPU_GIB * 1024 / gpu["total_mib"])
        torch.set_float32_matmul_precision("high")
        sample = self.tokenizer(text_target=["one", "эталон"], padding=True, return_tensors="pt")
        for ids, mask in zip(sample.input_ids, sample.attention_mask, strict=True):
            if ids[mask.bool()][-1].item() != self.tokenizer.eos_token_id:
                raise RuntimeError("Tokenizer omitted EOS from a training label")

    def model(self, method, initialize=None):
        torch = self.torch
        torch.manual_seed(SEED)
        model = self.model_class.from_pretrained(self.base_path, local_files_only=True)
        if method == "lora":
            from peft import LoraConfig, TaskType, get_peft_model

            model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=32, lora_alpha=64,
                                                    lora_dropout=0.05, target_modules=["q", "k", "v", "o"]))
        if initialize:
            state = torch.load(initialize, weights_only=True, map_location="cpu")
            model.load_state_dict(state["model"])
        model.to("cuda")
        return model

    def train(self, name, examples, steps, seconds, *, method="full", sampling="sqrt", initialize=None,
              learning_rate=5e-5, batch_size=32, save_checkpoint=True, probe_at=()):
        torch = self.torch
        run = self.run
        path = run.path / f"{name}.pt"
        phase_config = {"method": method, "sampling": sampling, "steps": steps, "batch_size": batch_size,
                        "learning_rate": learning_rate, "initialize": initialize.name if initialize else None,
                        "optimizer": "AdamW", "warmup_fraction": 0.03, "max_grad_norm": 1.0}
        phase_deadline = min(run.deadline - RESERVE, time.monotonic() + seconds)
        run.guard(phase_deadline)
        model = self.model(method, initialize=None if path.exists() else initialize)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=learning_rate, fused=True)
        warmup = max(1, round(steps * 0.03))

        def schedule(step):
            if step < warmup:
                return (step + 1) / warmup
            return max(0.1, 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        rng = random.Random(SEED)
        by_lang = defaultdict(list)
        for row in examples:
            by_lang[row.lang].append(row)
        langs = sorted(by_lang)
        weights = [math.sqrt(len(by_lang[lang])) for lang in langs]
        step = 0
        if path.exists():
            state = torch.load(path, weights_only=True, map_location="cpu")
            if state["config"] != phase_config:
                raise ValueError(f"Checkpoint configuration changed for {name}")
            model.load_state_dict(state["model"], strict=method != "lora")
            opt.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            rng.setstate(state["rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])
            step = state["step"]
            del state
            log(f"Resuming {name} at update {step}")
        started = time.monotonic()
        starting_step = step
        last_save = started
        last_loss = None
        draws = Counter()
        peak = 0
        torch.cuda.reset_peak_memory_stats()
        model.train()

        def save():
            run.guard()
            if method == "lora":
                state = {key: value for key, value in model.state_dict().items() if "lora_" in key}
            else:
                state = model.state_dict()
            payload = {"model": state, "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
                       "step": step, "rng": rng.getstate(), "cuda_rng": torch.cuda.get_rng_state(),
                       "config": phase_config}
            temp = path.with_suffix(".pt.part")
            try:
                torch.save(payload, temp)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
            log(f"Checkpoint {name} step={step}")

        try:
            while step < steps and time.monotonic() < phase_deadline and not STOP:
                run.guard()
                if sampling == "sqrt":
                    lang = rng.choices(langs, weights=weights, k=1)[0]
                    batch = rng.choices(by_lang[lang], k=batch_size)
                else:
                    batch = rng.choices(examples, k=batch_size)
                draws.update(item.lang for item in batch)
                total = sum(len(item.target.encode()) + 1 for item in batch)
                micro = min(run.args.micro_batch, batch_size)
                opt.zero_grad(set_to_none=True)
                last_loss = 0.0
                for offset in range(0, len(batch), micro):
                    part = batch[offset:offset + micro]
                    inputs = self.tokenizer([row.prompt for row in part], padding=True, return_tensors="pt").to("cuda")
                    labels = self.tokenizer(text_target=[row.target for row in part], padding=True, return_tensors="pt")
                    target = labels.input_ids.masked_fill(labels.attention_mask == 0, -100).to("cuda")
                    weight = labels.attention_mask.sum().item() / total
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(**inputs, labels=target, use_cache=False).loss * weight
                    if not torch.isfinite(loss).item():
                        raise RuntimeError(f"{name} nonfinite loss at update {step + 1}")
                    loss.backward()
                    last_loss += loss.detach().item()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                step += 1
                if step == 1 or step % 100 == 0 or step == steps:
                    peak = torch.cuda.max_memory_allocated() / GIB
                    elapsed = time.monotonic() - started
                    log(f"{name} {step}/{steps} loss={last_loss:.3f} peak={peak:.2f} GiB elapsed={elapsed:.0f}s")
                    run.status("training", phase=name, step=step, planned_steps=steps,
                               loss=last_loss, peak_gpu_gib=peak, elapsed_seconds=elapsed)
                if step in probe_at and phase_deadline - time.monotonic() > 5 * 60:
                    probe = self.evaluate_phase(f"{name}-{step}", model, kind="sentence")
                    model.train()
                    if not probe["diagnostics"]["eos"]:
                        log(f"{name} produced no EOS at update {step}; continuing to next check")
                if save_checkpoint and time.monotonic() - last_save >= 25 * 60 and not STOP:
                    save()
                    last_save = time.monotonic()
            if save_checkpoint and step and not STOP:
                save()
        except torch.cuda.OutOfMemoryError as error:
            raise SafeStop(f"{name} reached the GPU allocation cap; reduce --micro-batch for a fresh run") from error
        if step == starting_step and not path.is_file() and save_checkpoint:
            raise SafeStop(f"No training updates started in {name}")
        opt.zero_grad(set_to_none=True)
        opt.state.clear()
        # The measured peak includes gradients and optimizer state.
        memory = torch.cuda.max_memory_allocated() / GIB
        gc.collect()
        torch.cuda.empty_cache()
        return model, {"updates": step, "last_loss": last_loss, "peak_gpu_gib": memory,
                       "seconds": time.monotonic() - started, "checkpoint": path.name if path.is_file() else None,
                       "config": phase_config, "draws_this_session": dict(draws)}

    def generate(self, model, prompts, max_new_tokens):
        from glossing.igt import gloss_string_to_word_glosses

        torch = self.torch
        model.eval()
        predictions = {}
        statistics = Counter()
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i].encode()))
        batch_size = min(16, self.run.args.micro_batch * 2)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for offset in range(0, len(order), batch_size):
                self.run.guard(self.run.deadline - 30)
                indices = order[offset:offset + batch_size]
                inputs = self.tokenizer([prompts[i] for i in indices], padding=True, truncation=True,
                                        max_length=MAX_INPUT, return_tensors="pt").to("cuda")
                output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
                decoded = self.tokenizer.batch_decode(output, skip_special_tokens=True)
                for i, ids, text in zip(indices, output.tolist(), decoded, strict=True):
                    eos = self.tokenizer.eos_token_id in ids[1:]
                    statistics["total"] += 1
                    statistics["eos"] += eos
                    text = text.strip()
                    good = eos and bool(gloss_string_to_word_glosses(text))
                    statistics["usable"] += good
                    if good:
                        predictions[i] = text
        return predictions, {key: statistics[key] for key in ("total", "eos", "usable")}

    def evaluate_phase(self, name, model, kind):
        started = time.monotonic()
        self.run.status("evaluating", phase=name)
        if kind == "sentence":
            prompts = [sentence_prompt(row) for row in self.data.dev]
            answers, diagnostics = self.generate(model, prompts, max_new_tokens=448)
            output = [answers.get(i, fallback) for i, fallback in enumerate(self.fallback)]
        else:
            prompts, positions, rows = [], [], []
            for i, row in enumerate(self.data.dev):
                tokens = row["transcription"].split()
                lexicon = self.data.lexicon[row["glottocode"]]
                groups = []
                for j, token in enumerate(tokens):
                    group = known(lexicon, token)
                    groups.append(group or token)
                    if group is None:
                        positions.append((i, j))
                        prompts.append(word_prompt(row, " ".join(tokens[:j]), token, " ".join(tokens[j + 1:])))
                rows.append(groups)
            answers, diagnostics = self.generate(model, prompts, max_new_tokens=96)
            for i, answer in answers.items():
                if len(answer.split()) == 1:
                    row, word = positions[i]
                    rows[row][word] = answer
            diagnostics["single_group"] = sum(len(v.split()) == 1 for v in answers.values())
            output = [" ".join(words) for words in rows]
        metrics = evaluate(self.data, output)
        metrics["diagnostics"] = diagnostics
        metrics["seconds"] = time.monotonic() - started
        save_json(self.run.path / f"{name}-dev.json", metrics)
        log(f"{name} dev macro MER: {metrics['macro_mer']:.6f}, {diagnostics}")
        return metrics


def cleanup(torch):
    gc.collect()
    torch.cuda.empty_cache()


def experiment(run, gpu, base_path):
    import torch

    run.status("preparing", gpu=gpu)
    data = prepare(ROOT, run.args.broad_limit, SEED)
    save_json(run.path / "data.json", data.manifest)
    log(f"Prepared target={len(data.target)}, broad={len(data.broad)}, contextual word={len(data.word)}")
    base = evaluate(data, lookup(data))
    if not math.isclose(base["macro_mer"], 0.537152144794967, abs_tol=1e-10):
        raise RuntimeError("Lookup audit differs from the recorded official dev result")
    save_json(run.path / "lookup-dev.json", base)
    trainer = Trainer(run, data, base_path, gpu)
    check_file = run.path / "smoke.json"
    if check_file.is_file():
        smoke = json.loads(check_file.read_text())
    else:
        # Short, seeded examples across the five languages, used only on the training split.
        sample = []
        for lang in sorted(data.lexicon):
            candidates = sorted((row for row in data.target if row.lang == lang),
                                key=lambda row: len(row.target.encode()) + len(row.prompt.encode()))
            sample.extend(candidates[2:8])
        model, stats = trainer.train("smoke", sample, 325, 22 * 60, sampling="rows",
                                     learning_rate=3e-4, batch_size=16, save_checkpoint=False)
        answers, diag = trainer.generate(model, [row.prompt for row in sample], max_new_tokens=96)
        smoke = data.evaluator([answers.get(i, "UNK") for i in range(len(sample))], [row.target for row in sample])
        smoke.update(diagnostics=diag, training=stats)
        save_json(check_file, smoke)
        del model
        cleanup(torch)
    log(f"Smoke train MER={smoke['MER']:.3f}, {smoke['diagnostics']}")
    if smoke["diagnostics"]["eos"] < 0.85 * smoke["diagnostics"]["total"] or smoke["MER"] > 0.40:
        raise SafeStop("Memorization check failed; reserve GPU time until training is diagnosed")
    if run.args.smoke_only:
        return {"smoke": smoke, "lookup": base}

    results = {"lookup": base}

    def stage(name, examples, steps, seconds, kind="sentence", **kwargs):
        final_path = run.path / f"{name}-result.json"
        if final_path.is_file():
            result = json.loads(final_path.read_text())
        elif run.deadline - time.monotonic() > RESERVE + 15 * 60:
            trained, details = trainer.train(name, examples, steps, seconds, **kwargs)
            if STOP:
                raise SafeStop("Stop requested")
            metrics = trainer.evaluate_phase(name, trained, kind)
            result = {**metrics, "training": details}
            save_json(final_path, result)
            del trained
            cleanup(torch)
        else:
            log(f"Skipping {name}: close to the end of the runtime budget")
            return None
        results[name] = result
        save_json(run.path / "results.json", results)
        return result

    stage("lora-direct", data.target, 1500, 50 * 60, method="lora", probe_at=(500,))
    direct = stage("full-direct", data.target, 1500, 50 * 60, probe_at=(500,))
    broad_path = run.path / "broad.pt"
    broad_done = run.path / "broad-result.json"
    if not broad_done.is_file() and run.deadline - time.monotonic() > RESERVE + 1.5 * HOUR:
        # Preserve 90 minutes for target adaptation, sampler comparison and the word experiment.
        available = min(4.75 * HOUR, run.deadline - time.monotonic() - 1.5 * HOUR - RESERVE)
        model, training = trainer.train("broad", data.broad, 20_000, available, sampling="rows")
        save_json(broad_done, training)
        del model
        cleanup(torch)
    if broad_done.is_file() and broad_path.is_file() and not STOP:
        results["broad_training"] = json.loads(broad_done.read_text())
        stage("warm-target", data.target, 1500, 45 * 60, initialize=broad_path)
        stage("warm-target-by-rows", data.target, 1500, 35 * 60, sampling="rows", initialize=broad_path)
    elif direct and not STOP:
        stage("full-by-rows", data.target, 1500, 35 * 60, sampling="rows")
    if not STOP:
        full_names = ("full-direct", "warm-target", "warm-target-by-rows", "full-by-rows")
        candidates = [name for name in full_names if name in results and (run.path / f"{name}.pt").is_file()]
        best = min(candidates, key=lambda name: results[name]["macro_mer"]) if candidates else None
        initialize = run.path / f"{best}.pt" if best else None
        stage("word-lookup", data.word, 1500, 55 * 60, kind="word", initialize=initialize)
    return results


def main():
    args = parse_args()
    os.chdir(ROOT)
    if args.audit:
        data = prepare(ROOT, args.broad_limit, SEED)
        print(json.dumps({"data": data.manifest, "lookup": evaluate(data, lookup(data))}, ensure_ascii=False, indent=2))
        return 0
    if sys.platform != "linux":
        raise SystemExit("GPU training requires the Linux A100 host; --audit can run on macOS")
    if not (ROOT / "experiments").resolve().is_relative_to(ROOT):
        raise SystemExit("experiments must stay inside the project")
    if args.resume:
        args.resume = args.resume.resolve()
        if args.resume.parent != ROOT / "experiments":
            raise SystemExit("The run directory must be directly under this project's experiments/")
    if os.environ.get("FIELD_MATTERS_TIMEOUT") != "1":
        seconds = args.hours * HOUR
        if args.resume:
            settings = json.loads((args.resume / "settings.json").read_text())
            seconds = min(9 * HOUR, settings["start"] + settings["hours"] * HOUR - time.time())
        if seconds <= 90:
            raise SystemExit("Original wall-clock budget expired")
        os.execvpe("timeout", ["timeout", "--kill-after=90s", f"{int(seconds) - 90}s",
                               sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]],
                   {**os.environ, "FIELD_MATTERS_TIMEOUT": "1"})
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)
    with (ROOT / ".existing-set-a100.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A project GPU job already holds the lock") from None
        run = Run(args)
        log(f"Run folder {run.path}")
        try:
            gpu = check_resources()
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                os.environ[key] = "2"
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                              TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
            base_path = offline_model()
            for name in ("tmp", "cache"):
                (run.path / name).mkdir(exist_ok=True)
            cache = str(run.path / "cache")
            os.environ.update(TMPDIR=str(run.path / "tmp"), XDG_CACHE_HOME=cache, CUDA_CACHE_PATH=cache,
                              HF_HOME=cache, HF_HUB_CACHE=cache, HUGGINGFACE_HUB_CACHE=cache,
                              TRANSFORMERS_CACHE=cache, TORCH_HOME=cache, TRITON_CACHE_DIR=cache)
            run.settings.update(gpu=gpu, script_sha256=sha256(Path(__file__)),
                                data_script_sha256=sha256(ROOT / "existing_set_data.py"),
                                dependencies={k: version(k) for k in ("torch", "transformers", "peft", "pyarrow", "glossing")})
            save_json(run.path / "settings.json", run.settings)
            log(f"Preflight passed {gpu}")
            results = experiment(run, gpu, base_path)
            save_json(run.path / "results.json", results)
            run.status("completed", measured=[k for k, v in results.items() if "macro_mer" in v])
            log("Experiment complete")
        except SafeStop as error:
            run.status("stopped", reason=str(error))
            log(str(error))
            return 2
        except BaseException as error:
            run.status("failed", reason=f"{type(error).__name__}: {error}")
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
