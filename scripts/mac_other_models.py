"""Run the independent generator and XLM-R comparisons locally on Apple MPS."""

import argparse
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts.compare_byt5_mac import MODELS, ROOT, dev_inputs, metrics, sample_batches
from scripts.existing_set_data import prepare
from scripts.mac_decode_ablation import MacInference, aligned_glosses, ambiguous_pools, choose, read_json
from scripts.mac_training_ablation import STEPS, TRAIN_BATCH, all_inputs, direct_metrics, evaluate_adapter
from scripts.refine_existing_set import project
from scripts.rerank_qwen_mac import QWEN_REVISION
from scripts.run_existing_set import SEED, log, save_json

HUB = Path.home() / ".cache/huggingface/hub"
QWEN = HUB / "models--Qwen--Qwen3-8B/snapshots" / QWEN_REVISION


def snapshot(name, cache=ROOT / "experiments/.mac-models"):
    folder = cache / ("models--" + name.replace("/", "--"))
    ready = folder / "experiment-ready"
    return folder / "snapshots" / ready.read_text().strip()


def train_classifier(inference, model, tokenizer, batches, training_example, batch_rows):
    torch = inference.torch
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    model.train()
    for step, batch in enumerate(batches, 1):
        inference.guard()
        items = training_example(batch)
        optimizer.zero_grad(set_to_none=True)
        value = 0.0
        for offset in range(0, len(items), batch_rows):
            micro = items[offset:offset + batch_rows]
            encoded = tokenizer([prompt for prompt, _ in micro], truncation=True, max_length=512,
                                padding=True, return_tensors="pt").to("mps")
            labels = torch.tensor([label for _, label in micro], device="mps")
            loss = model(**encoded, labels=labels).loss * (len(micro) / len(items))
            value += loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"nonfinite classifier loss at update {step}")
            loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == len(batches):
            log(f"XLM-R update {step}/{len(batches)} loss={value:.3f}")


def classifier(inference, n, folder, batches, training_example):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch = inference.torch
    torch.manual_seed(SEED)
    base = snapshot("FacebookAI/xlm-roberta-base")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=n, local_files_only=True,
                                                               dtype=torch.bfloat16)
    settings = {"steps": len(batches), "batch_size": len(batches[0]), "seed": SEED, "classes": n, "revision": base.name}
    status = folder / "training.json"
    if status.is_file() and read_json(status) == settings and (folder / "adapter_model.safetensors").is_file():
        return PeftModel.from_pretrained(model, folder).eval().to("mps"), tokenizer
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05,
                                            target_modules=["query", "key", "value"],
                                            modules_to_save=["classifier"])).to("mps")
    train_classifier(inference, model, tokenizer, batches, training_example, batch_rows=8)
    model.save_pretrained(folder)
    save_json(status, settings)
    return model.eval(), tokenizer


def classifier_predictions(inference, model, tokenizer, prompts, *, allowed=None):
    torch = inference.torch
    predictions = []
    with torch.inference_mode():
        for offset in range(0, len(prompts), 32):
            inference.guard()
            encoded = tokenizer(prompts[offset:offset + 32], truncation=True, max_length=512,
                                padding=True, return_tensors="pt").to("mps")
            logits = model(**encoded).logits.float()
            if allowed is None:
                predictions.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
            else:
                scores = logits.cpu()
                for row, label_ids in zip(scores, allowed[offset:offset + len(scores)], strict=True):
                    predictions.append(label_ids[int(row[label_ids].argmax())])
    return predictions


def xlmr_reranking(inference, data, directory):
    fixed, unknown = dev_inputs(data)
    archive = read_json(directory.parent / "e1/pools.json")
    pools, scores = archive["expanded"], archive["scores"]
    control = choose(scores, pools, archive["baseline_choices"])
    if len(pools) != len(unknown):
        raise ValueError("Candidate positions do not match the E1 evaluation")
    labels = defaultdict(Counter)
    word_labels = defaultdict(Counter)
    for example in data.word:
        labels[example.lang][example.target] += 1
        marked = example.prompt.partition(" <")[2].partition("> ")[0]
        if marked:
            word_labels[example.lang, marked.casefold()][example.target] += 1
    rng = random.Random(SEED)

    def pair(prompt, option):
        return f"{prompt}\ncandidate: {option}"

    def samples(batch):
        rows = []
        for item in batch:
            marked = item.prompt.partition(" <")[2].partition("> ")[0]
            alternatives = [label for label in word_labels[item.lang, marked.casefold()] if label != item.target]
            alternatives = alternatives or [label for label, _ in labels[item.lang].most_common(64) if label != item.target]
            wrong = rng.choice(alternatives)
            rows.extend(((pair(item.prompt, item.target), 1), (pair(item.prompt, wrong), 0)))
        return rows

    batches = sample_batches(data.word, STEPS, TRAIN_BATCH)
    model, tokenizer = classifier(inference, 2, directory / "adapter", batches, samples)

    def alternatives(prompts, candidates, incumbent):
        requests = [(i, label, pair(prompt, label))
                    for i, (prompt, pool) in enumerate(zip(prompts, candidates, strict=True)) if len(pool) > 1
                    for label in pool]
        votes = [dict.fromkeys(pool, 0.0) for pool in candidates]
        predictions = classifier_predictions(inference, model, tokenizer, [p for _, _, p in requests])
        for (i, label, _), score in zip(requests, predictions, strict=True):
            votes[i][label] = score
        return choose(votes, candidates, incumbent), len(requests)

    chosen, unknown_requests = alternatives([entry[3] for entry in unknown], pools, control)
    positions, prompts, known_pools, incumbent, _ = ambiguous_pools(data)
    known, known_requests = alternatives(prompts, known_pools, incumbent)
    del model
    inference.clean()
    byt5 = inference.model(directory.parent / "local-small")
    known_by = choose(inference.score(byt5, prompts, known_pools, "e2_reference"), known_pools, incumbent)
    del byt5
    inference.clean()
    fixed_by = [row.split() for row in project(fixed, positions, known_by)]
    fixed_xlm = [row.split() for row in project(fixed, positions, known)]
    return {"candidate_source": "same E1 and E2 word candidate pools",
            "e1_only": {"byt5_scores": metrics(data, fixed, unknown, control), "xlm_r": metrics(data, fixed, unknown, chosen)},
            "e1_and_e2": {"byt5_scores": metrics(data, fixed_by, unknown, control),
                          "xlm_r": metrics(data, fixed_xlm, unknown, chosen)},
            "candidate_count": {"unknown": unknown_requests, "ambiguous": known_requests},
            "training": read_json(directory / "adapter/training.json")}


def direct_models(inference, data, directory):
    from glossing.igt import gloss_string_to_word_glosses

    base = ROOT / "experiments/.byt5-cache/models--google--byt5-base/snapshots" / MODELS["base"]
    adapter = directory.parent / "e4/base"
    metadata = read_json(adapter / "training.json")
    if (metadata["steps"], metadata["batch_size"], metadata["seed"]) != (STEPS, TRAIN_BATCH, SEED):
        raise ValueError("E4 ByT5-base was trained with a different schedule")
    fixed, words = all_inputs(data)
    by_word, by_answers = evaluate_adapter(inference, data, base, adapter, fixed, words, direct=True, return_answers=True)
    save_json(directory / "byt5-base-dev.json", by_word)
    label_keys = sorted({(ex.lang, ex.target) for ex in data.word})
    ids = {key: index for index, key in enumerate(label_keys)}
    allowed = defaultdict(list)
    for i, (lang, _) in enumerate(label_keys):
        allowed[lang].append(i)

    def classify(batch):
        return [(ex.prompt, ids[ex.lang, ex.target]) for ex in batch]

    batches = sample_batches(data.word, STEPS, TRAIN_BATCH)
    model, tokenizer = classifier(inference, len(label_keys), directory / "xlmr", batches, classify)
    selected = classifier_predictions(inference, model, tokenizer, [item[3] for item in words],
                                      allowed=[allowed[data.dev[i]["glottocode"]] for _, (i, _), _, _ in words])
    normalized_labels = [gloss_string_to_word_glosses(label) for _, label in label_keys]
    # Match the generator's fallback when a proposal has no valid gloss group.
    predictions = [label_keys[label][1] if len(normalized_labels[label]) == 1 else word[2]
                   for word, label in zip(words, selected, strict=True)]
    classifier_fallbacks = Counter(data.dev[word[1][0]]["glottocode"]
                                   for word, label in zip(words, selected, strict=True)
                                   if len(normalized_labels[label]) != 1)
    label_inventory = {(lang, normalized[0]) for (lang, _), normalized in zip(label_keys, normalized_labels, strict=True)
                       if len(normalized) == 1}
    coverage = {"in_inventory": Counter(), "outside_inventory": Counter()}
    for i, lang, gold in aligned_glosses(data, words):
        section = "in_inventory" if (lang, gold[0]) in label_inventory else "outside_inventory"
        coverage[section]["scorable"] += 1
        coverage[section]["byt5_correct"] += gloss_string_to_word_glosses(by_answers[i]) == gold
        coverage[section]["xlm_r_correct"] += gloss_string_to_word_glosses(predictions[i]) == gold
    return {"byt5_base": by_word, "xlm_r_base": direct_metrics(data, fixed, words, predictions),
            "label_coverage": coverage,
            "xlm_r_fallbacks_to_surface": classifier_fallbacks,
            "common_outputs": {"byt5_base": Counter(by_answers).most_common(8),
                               "xlm_r_base": Counter(label_keys[label][1] for label in selected).most_common(8)},
            "xlm_r_training": read_json(directory / "xlmr/training.json"),
            "train_pairs": len(data.word), "label_classes": len(label_keys), "updates": STEPS, "batch_size": TRAIN_BATCH}


def qwen_generator(inference, data, directory):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from glossing.igt import gloss_string_to_word_glosses

    torch = inference.torch
    torch.manual_seed(SEED)
    torch.mps.set_per_process_memory_fraction(0.70)
    tokenizer = AutoTokenizer.from_pretrained(QWEN, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(QWEN, local_files_only=True, use_safetensors=True,
                                               dtype=torch.bfloat16, attn_implementation="sdpa",
                                               device_map={"": "mps"})
    adapter = directory / "adapter"
    status = directory / "training.json"

    def prefix(prompt):
        thread = [{"role": "system", "content": "Return only one interlinear gloss group for the marked word."},
                  {"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(thread, add_generation_prompt=True, enable_thinking=False)["input_ids"]

    def encode(prompt, gloss):
        ids = prefix(prompt)
        target = tokenizer.encode(gloss, add_special_tokens=False) + [tokenizer.eos_token_id]
        return ids + target, target

    def qwen_batch(items):
        ids = [record[0] for record in items]
        encoded = tokenizer.pad({"input_ids": ids}, padding=True, return_attention_mask=True, return_tensors="pt").to("mps")
        width = max(len(target) for _, target in items)
        labels = torch.tensor([[-100] * (width - len(target)) + target for _, target in items], device="mps")
        return encoded, labels

    peak = torch.mps.driver_allocated_memory()
    if status.is_file():
        training = read_json(status)
        model = PeftModel.from_pretrained(model, adapter)
    else:
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
                                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-4)
        model.train()
        batches = sample_batches(data.word, STEPS, TRAIN_BATCH)
        for step, batch in enumerate(batches, 1):
            inference.guard()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for offset in range(0, len(batch), 2):
                inputs, labels = qwen_batch([encode(ex.prompt, ex.target) for ex in batch[offset:offset + 2]])
                pos = (inputs.attention_mask.long().cumsum(-1) - 1).clamp_min_(0)
                # Only the previous positions for the answer and its EOS need vocabulary logits.
                result = model(**inputs, position_ids=pos, logits_to_keep=labels.size(1) + 1, use_cache=False)
                logits = result.logits[:, :-1].reshape(-1, result.logits.size(-1)).float()
                loss = torch.nn.functional.cross_entropy(logits, labels.flatten()) / (len(batch) // 2)
                value = loss.item()
                if not math.isfinite(value):
                    raise FloatingPointError(f"nonfinite Qwen loss at update {step}")
                losses.append(value)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            peak = max(peak, torch.mps.driver_allocated_memory())
            if step == 1 or step % 25 == 0 or step == len(batches):
                log(f"Qwen update {step}/{len(batches)} loss={sum(losses):.3f}, MPS {peak / 2**30:.2f} GiB")
        optimizer.zero_grad(set_to_none=True)
        del optimizer, result, logits, loss
        inference.clean()
        model.save_pretrained(adapter)
        training = {"steps": STEPS, "batch_size": TRAIN_BATCH, "seed": SEED, "last_loss": sum(losses),
                    "sampled_train_peak_mps_driver_gib": peak / 2**30}
        save_json(status, training)
    fixed, words = dev_inputs(data)
    answers = [item[2] for item in words]
    ids = [prefix(item[3]) for item in words]
    order = sorted(range(len(words)), key=lambda i: len(ids[i]))
    accepted = 0
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(order), 8):
            inference.guard()
            batch = order[offset:offset + 8]
            inputs = tokenizer.pad({"input_ids": [ids[i] for i in batch]}, padding=True, return_attention_mask=True,
                                   return_tensors="pt").to("mps")
            outputs = model.generate(**inputs, max_new_tokens=36, do_sample=False, num_beams=1)
            continuations = outputs[:, inputs.input_ids.shape[1]:].cpu()
            peak = max(peak, torch.mps.driver_allocated_memory())
            for i, generated, answer in zip(batch, continuations.tolist(),
                                            tokenizer.batch_decode(continuations, skip_special_tokens=True), strict=True):
                answer = answer.strip()
                if tokenizer.eos_token_id in generated and len(answer.split()) == 1 and gloss_string_to_word_glosses(answer):
                    answers[i] = answer
                    accepted += 1
            if offset % 128 == 0:
                log(f"Qwen dev {offset + len(batch)}/{len(order)}")
    control = read_json(directory.parent / "e4/report.json")
    return {"model": "Qwen/Qwen3-8B", "revision": QWEN_REVISION, "training": training,
            "accepted": accepted, "qwen": metrics(data, fixed, words, answers), "byt5_base": control["base"],
            "sampled_peak_mps_driver_gib": peak / 2**30}


def main():
    runs = {"e5": qwen_generator, "e9": xlmr_reranking, "e10": direct_models}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=runs)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--max-minutes", type=int, default=120)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    inference = MacInference(args.directory, args.max_minutes)
    data = prepare(ROOT, broad_limit=1, seed=SEED)
    started = time.monotonic()
    result = runs[args.experiment](inference, data, args.directory)
    result["seconds"] = time.monotonic() - started
    save_json(args.directory / "report.json", result)
    log(f"{args.experiment} finished: {args.directory / 'report.json'}")


if __name__ == "__main__":
    main()
