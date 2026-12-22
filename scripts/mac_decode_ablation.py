"""Evaluate bounded changes to the saved ByT5 system on the Mac."""

import argparse
import json
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from scripts.compare_byt5_mac import LORA_RANK, MODELS, ROOT, dev_inputs, metrics, sample_batches, train
from scripts.compare_existing_set_hybrids import word_positions
from scripts.existing_set_data import corpus_rows, prepare, sha256, text_key, word_prompt
from scripts.refine_existing_set import CHECKPOINTS, Inference, project, requests
from scripts.run_existing_set import SEED, log, save_json

REFINEMENT = ROOT / "experiments/existing-set-refine-20261201T074618356887Z"
CHECKPOINT_DIR = ROOT / "experiments/.mac-checkpoints"
SMALL = ROOT / "experiments/.byt5-cache/models--google--byt5-small/snapshots" / MODELS["small"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_dev():
    data = prepare(ROOT, broad_limit=1, seed=SEED)
    saved = read_json(REFINEMENT / "dev-word-choices.json")
    provenance = read_json(REFINEMENT / "refine-dev.json")
    for name, digest in provenance["data"].items():
        if data.manifest[name]["sha256"] == digest:
            continue
        if name == "evaluator":
            from hashlib import sha256 as hash_bytes

            current = (ROOT / data.manifest["evaluator"]["path"]).read_bytes()
            prefix = current.partition(b"\ndef evaluate_gloss_df(")[0].rstrip(b"\r\n")
            if hash_bytes(prefix).hexdigest() == digest:
                continue
        raise ValueError(f"Dataset audit mismatch for {name}")
    fixed, unknown = dev_inputs(data)
    for i, pos, _, _ in unknown:
        if saved["positions"][i] != list(pos):
            raise ValueError("Saved candidate positions differ")
    baseline = [saved["outputs"]["consensus"][i] for i, *_ in unknown]
    pools = [list(saved["scores"]["primary"][i]) for i, *_ in unknown]
    original = metrics(data, fixed, unknown, baseline)
    if not math.isclose(original["macro_mer"], 0.3810262211443802, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Saved baseline MER differs")
    return data, fixed, unknown, baseline, pools, original, provenance


class MacInference(Inference):
    def __init__(self, directory, minutes, base=SMALL):
        super().__init__(directory, "mps", None, base)
        if not self.torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is required")
        self.torch.mps.set_per_process_memory_fraction(0.65)
        self.deadline = time.monotonic() + minutes * 60

    def guard(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("MPS experiment exceeded its wall-clock budget")

    def model(self, checkpoint):
        self.guard()
        model = self.model_class.from_pretrained(self.base, local_files_only=True, dtype=self.torch.bfloat16)
        if checkpoint.is_dir():
            from peft import PeftModel

            return PeftModel.from_pretrained(model, checkpoint).eval().to("mps")
        state = self.torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
        model.load_state_dict(state["model"])
        del state
        return model.eval().to("mps")

    def clean(self):
        super().clean()
        self.torch.mps.empty_cache()

    def beam(self, model, prompts, name, width):
        from glossing.igt import gloss_string_to_word_glosses

        answers = [[] for _ in prompts]
        with self.torch.inference_mode():
            for batch in self.batches(f"beams_{name}", prompts, 12):
                encoded = self.encode([prompts[i] for i in batch])
                ids = model.generate(**encoded, num_beams=width, num_return_sequences=width,
                                     max_new_tokens=96, do_sample=False, early_stopping=True).cpu()
                labels = self.tokenizer.batch_decode(ids, skip_special_tokens=True)
                for j, (tokens, gloss) in enumerate(zip(ids.tolist(), labels, strict=True)):
                    gloss = gloss.strip()
                    if (self.tokenizer.eos_token_id in tokens[1:] and len(gloss.split()) == 1
                            and gloss_string_to_word_glosses(gloss)):
                        answers[batch[j // width]].append(gloss)
        return answers


def load_models(provenance):
    if "local_adapter" in provenance:
        return {"local": Path(provenance["local_adapter"])}
    checkpoints = {key: CHECKPOINT_DIR / file for key, file in CHECKPOINTS.items()}
    for name, path in checkpoints.items():
        compact = path.with_suffix(".mps.pt")
        if compact.is_file():
            import torch

            payload = torch.load(compact, weights_only=True, mmap=True, map_location="cpu")
            observed = payload["source_sha256"]
            checkpoints[name] = compact
        else:
            observed = sha256(path)
        if observed != provenance["checkpoint_sha256"][name]:
            raise ValueError(f"Checkpoint digest mismatch for {name}")
    return checkpoints


def score_models(inference, checkpoints, prompts, pools):
    scores = []
    for name, path in checkpoints.items():
        model = inference.model(path)
        scores.append(inference.score(model, prompts, pools, f"score_{name}"))
        del model
        inference.clean()
    return [{word: sum(score[i][word] for score in scores) for word in pool}
            for i, pool in enumerate(pools)]


def choose(scores, pools, baseline):
    return [max(pool, key=lambda word: (row[word], word == old))
            for row, pool, old in zip(scores, pools, baseline, strict=True)]


def aligned_glosses(data, words):
    from glossing.igt import gloss_string_to_word_glosses

    from scripts.compare_existing_set_hybrids import word_positions

    for index, (_, (i, j), _, _) in enumerate(words):
        row = data.dev[i]
        reference = row["glosses"].split()
        source = row["transcription"].split()
        if len(reference) != len(source):
            src, dst = word_positions(source), word_positions(reference)
            if j not in src or len(src) != len(dst):
                continue
            j = dst[src.index(j)]
        gold = gloss_string_to_word_glosses(reference[j])
        if len(gold) == 1:
            yield index, row["glottocode"], gold


def candidate_recall(data, unknown, pools):
    from glossing.igt import gloss_string_to_word_glosses

    counts = defaultdict(Counter)
    for index, glottocode, gold in aligned_glosses(data, unknown):
        by_language = counts[glottocode]
        by_language["scorable"] += 1
        by_language["available"] += any(gloss_string_to_word_glosses(word) == gold for word in pools[index])
    return {"languages": counts, "total": sum(counts.values(), Counter())}


def expand_with_beams(ctx, directory, minutes):
    data, fixed, unknown, baseline, pools, original, provenance = ctx
    inference = MacInference(directory, minutes)
    checkpoints = load_models(provenance)
    prompts = [item[3] for item in unknown]
    if "local_adapter" in provenance:
        model = inference.model(checkpoints["local"])
        greedy = inference.generate(model, prompts, "local_greedy")
        del model
        inference.clean()
        accents = requests(data, data.dev)[3]
        baseline = [answer or entry[2] for entry, answer in zip(unknown, greedy, strict=True)]
        pools = [list(dict.fromkeys(option for option in (entry[2], accents[entry[0]], answer) if option))
                 for entry, answer in zip(unknown, greedy, strict=True)]
    expanded = [pool.copy() for pool in pools]
    for name, path in checkpoints.items():
        model = inference.model(path)
        for pool, answers in zip(expanded, inference.beam(model, prompts, name, 4), strict=True):
            pool.extend(word for word in dict.fromkeys(answers) if word not in pool)
        del model
        inference.clean()
    log(f"Expanded {sum(a != b for a, b in zip(pools, expanded, strict=True))}/{len(pools)} pools")
    scores = score_models(inference, checkpoints, prompts, expanded)
    matched = choose(scores, pools, baseline)
    selected = choose(scores, expanded, baseline)
    save_json(directory / "pools.json", {"baseline": pools, "expanded": expanded, "scores": scores,
                                       "baseline_choices": matched, "beam_choices": selected, "mode": list(checkpoints)})
    return {"saved_baseline": original, "matched_baseline": metrics(data, fixed, unknown, matched),
            "beam4": metrics(data, fixed, unknown, selected), "recall_before": candidate_recall(data, unknown, pools),
            "recall_after": candidate_recall(data, unknown, expanded)}


def form_key(word):
    return unicodedata.normalize("NFC", word).casefold()


def ambiguous_pools(data):
    forms = defaultdict(Counter)
    for example in data.target:
        source = example.prompt.removeprefix(f"gloss {example.lang}: ").partition("\ntranslation: ")[0].split()
        labels = example.target.split()
        if len(source) == len(labels):
            for word, label in zip(source, labels, strict=True):
                forms[example.lang, form_key(word)][label] += 1
    positions, prompts, pools, incumbent = [], [], [], []
    priors = []
    for i, row in enumerate(data.dev):
        tokens = row["transcription"].split()
        for j, word in enumerate(tokens):
            key = form_key(word)
            counts = forms[row["glottocode"], key]
            reference = data.lexicon[row["glottocode"]].get(key)
            if len(counts) > 1 and reference in counts:
                positions.append((i, j))
                incumbent.append(reference)
                prompts.append(word_prompt(row, " ".join(tokens[:j]), word, " ".join(tokens[j + 1:])))
                pools.append(sorted(counts))
                priors.append({label: math.log(counts[label] / counts.total()) for label in counts})
    return positions, prompts, pools, incumbent, priors


def ambiguous_word_lookup(ctx, directory, minutes):
    data, fixed, unknown, baseline, _, original, provenance = ctx
    positions, prompts, pools, incumbent, priors = ambiguous_pools(data)
    input_rows = [row.split() for row in project(fixed, [entry[1] for entry in unknown], baseline)]
    inference = MacInference(directory, minutes)
    scores = score_models(inference, load_models(provenance), prompts, pools)
    adjusted = [{label: row[label] + 0.25 * frequencies[label] for label in row}
                for row, frequencies in zip(scores, priors, strict=True)]
    variants = {"context_only": choose(scores, pools, incumbent), "context_plus_frequency": choose(adjusted, pools, incumbent)}
    result = {"baseline": original, "ambiguous_positions": len(positions)}
    for name, selected in variants.items():
        completed = [row.split() for row in project(input_rows, positions, selected)]
        predictions = [completed[i][j] for _, (i, j), _, _ in unknown]
        result[name] = metrics(data, completed, unknown, predictions)
        result[name]["switched"] = sum(a != b for a, b in zip(incumbent, selected, strict=True))
    return result


def split_segments(value):
    return tuple(re.split("[-=]", value))


def segment_examples(data):
    """Extract literal segment/gloss pairs from already-audited, aligned training rows."""
    keys = {(ex.lang, text_key(ex.prompt.removeprefix(f"gloss {ex.lang}: ").partition("\ntranslation: ")[0]))
            for ex in data.target}
    path = ROOT / data.manifest["train"]["path"]
    columns = ["glottocode", "transcription", "segmentation", "glosses", "translation"]
    for row in corpus_rows(path, columns):
        lang, raw = row["glottocode"], row["transcription"]
        key = (lang, text_key(raw))
        if key not in keys:
            continue
        keys.remove(key)
        source, segmentation, labels = raw.split(), (row["segmentation"] or "").split(), row["glosses"].split()
        src, seg, dst = (list(range(len(words))) for words in (source, segmentation, labels))
        if len(src) != len(seg) or len(seg) != len(dst):
            src, seg, dst = map(word_positions, (source, segmentation, labels))
            if len(src) != len(seg) or len(seg) != len(dst):
                continue
            anchors = [data.lexicon[lang].get(form_key(source[i])) == labels[k]
                       for i, k in zip(src, dst, strict=True) if form_key(source[i]) in data.lexicon[lang]]
            if not anchors or not all(anchors):
                continue
        for i, j, k in zip(src, seg, dst, strict=True):
            segments = split_segments(segmentation[j])
            glosses = split_segments(labels[k])
            if not (len(segments) == len(glosses) and all(segments) and all(glosses)
                    and form_key("".join(segments)) == form_key(source[i])
                    and any(char.isalpha() for char in source[i])):
                continue
            prompt = word_prompt(row, " ".join(source[:i]), source[i], " ".join(source[i + 1:]))
            yield lang, prompt, labels[k], segments, glosses


def morphology_candidates(data, unknown):
    by_segments = defaultdict(Counter)
    patterns = defaultdict(Counter)

    def pattern(glosses):
        return tuple(gloss if gloss.isupper() else "*" for gloss in glosses)

    rows = Counter()
    for lang, _, _, segments, glosses in segment_examples(data):
        rows[lang] += 1
        patterns[lang][pattern(glosses)] += 1
        for segment, gloss in zip(segments, glosses, strict=True):
            by_segments[lang, form_key(segment)][gloss] += 1

    def analyze(lang, raw):
        word = form_key(raw)
        stack = [[] for _ in range(len(word) + 1)]
        stack[0] = [(0.0, ())]
        for i in range(len(word)):
            for cost, labels in sorted(stack[i], reverse=True)[:16]:
                if len(labels) >= 6:
                    continue
                for j in range(i + 1, len(word) + 1):
                    counts = by_segments.get((lang, word[i:j]))
                    if counts:
                        stack[j].extend((cost + math.log(count / counts.total()) - 0.25, (*labels, gloss))
                                        for gloss, count in counts.most_common(3))
        rankings = sorted(((cost + 0.2 * math.log1p(patterns[lang][pattern(labels)]), "-".join(labels))
                           for cost, labels in stack[-1]
                           if len(labels) > 1 and pattern(labels) in patterns[lang]), reverse=True)
        return list(dict.fromkeys(label for _, label in rankings))[:4]

    predictions = [analyze(data.dev[i]["glottocode"], word) for _, (i, _), word, _ in unknown]
    return predictions, rows


def morphology_ablation(ctx, directory, minutes):
    data, fixed, unknown, baseline, pools, original, provenance = ctx
    added, rows = morphology_candidates(data, unknown)
    expanded = [list(dict.fromkeys([*pool, *proposals])) for pool, proposals in zip(pools, added, strict=True)]
    inference = MacInference(directory, minutes)
    scores = score_models(inference, load_models(provenance), [item[3] for item in unknown], expanded)
    matched = choose(scores, pools, baseline)
    improved = choose(scores, expanded, baseline)
    save_json(directory / "pools.json", {"baseline": pools, "expanded": expanded, "scores": scores})
    return {"saved_baseline": original, "matched_baseline": metrics(data, fixed, unknown, matched),
            "morphology": metrics(data, fixed, unknown, improved), "source": "clean PolyGloss train",
            "aligned_words": rows, "expanded_positions": sum(a != b for a, b in zip(pools, expanded, strict=True)),
            "recall_before": candidate_recall(data, unknown, pools), "recall_after": candidate_recall(data, unknown, expanded)}


def grammar_ablation(ctx, directory, minutes):
    data, fixed, unknown, baseline, pools, original, _ = ctx

    saved = read_json(REFINEMENT / "dev-word-choices.json")
    # Forbes (2021), §2.1, describes the Gitksan noun-class clitics =hl and =s.
    # Expand their surface forms using our aligned training data.
    endings = {"CN": {"hl"}, "PN": {"s"}}
    training_support = {label: Counter() for label in endings}
    for lang, _, _, source, gloss in segment_examples(data):
        if lang == "gitx1241" and gloss[-1] in endings:
            suffix = form_key(source[-1])
            endings[gloss[-1]].add(suffix)
            training_support[gloss[-1]][suffix] += 1
    ending_tuples = {label: tuple(values) for label, values in endings.items()}

    def permitted(form, candidate):
        suffixes = ending_tuples.get(split_segments(candidate)[-1])
        return suffixes is None or form.endswith(suffixes)

    result = []
    compared = Counter()
    for (i, (row, _), word, _), incumbent, pool in zip(unknown, baseline, pools, strict=True):
        if data.dev[row]["glottocode"] != "gitx1241":
            result.append(incumbent)
            continue
        form = form_key(word).rstrip(".,!?")
        valid = [candidate for candidate in pool if permitted(form, candidate)]
        compared["gitksan_positions"] += 1
        compared["positions_with_rejected_candidates"] += len(pool) != len(valid)
        compared["positions_without_valid_candidates"] += not valid
        result.append(max(valid, key=lambda word: (
            sum(saved["scores"][name][i][word] for name in CHECKPOINTS), word == incumbent
        )) if valid and incumbent not in valid else incumbent)
    return {"baseline": original, "grammar_filter": metrics(data, fixed, unknown, result),
            "source": "https://aclanthology.org/2021.sigmorphon-1.21.pdf#page=3",
            "rule": "Gitksan final CN and PN markers must match the corresponding documented or train-attested suffix",
            "endings": {label: sorted(values) for label, values in endings.items()}, "training_support": training_support,
            "filter_counts": compared, "changed_positions": sum(a != b for a, b in zip(result, baseline, strict=True))}


def local_control(data, directory, minutes, steps):
    from peft import LoraConfig, TaskType, get_peft_model

    inference = MacInference(directory, minutes)
    torch = inference.torch
    torch.manual_seed(SEED)
    model = inference.model_class.from_pretrained(SMALL, local_files_only=True, dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=LORA_RANK,
                                            lora_alpha=2 * LORA_RANK, lora_dropout=0.05,
                                            target_modules=["q", "k", "v", "o"])).to("mps")
    losses = train(model, inference.tokenizer, sample_batches(data.word, steps, 8), torch, inference.guard)
    model.save_pretrained(directory)
    save_json(directory / "training.json", {"steps": steps, "batch_size": 8, "seed": SEED, "last_loss": losses[-1]})
    del model
    inference.clean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    functions = {"e1": expand_with_beams, "e2": ambiguous_word_lookup, "e3": morphology_ablation,
                 "e7": grammar_ablation}
    parser.add_argument("experiment", choices=functions)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--max-minutes", type=int, default=40)
    parser.add_argument("--local-adapter", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    ctx = list(load_dev())
    if args.local_adapter:
        ctx[6]["local_adapter"] = str(args.local_adapter.resolve())
        if args.experiment == "e1":
            if not (args.local_adapter / "training.json").is_file():
                local_control(ctx[0], args.local_adapter, args.max_minutes, args.steps)
        elif args.experiment != "e7":
            archive = read_json(args.directory.parent / "e1" / "pools.json")
            ctx[3], ctx[4] = archive["baseline_choices"], archive["baseline"]
            ctx[5] = metrics(ctx[0], ctx[1], ctx[2], ctx[3])
    result = functions[args.experiment](ctx, args.directory, args.max_minutes)
    save_json(args.directory / "report.json", result)
    log(f"{args.experiment} finished: {args.directory / 'report.json'}")


if __name__ == "__main__":
    main()
