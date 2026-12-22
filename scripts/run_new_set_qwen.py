"""Compare local Qwen3-8B prompting on new_set dev and export the selected policy."""

import argparse
import io
import json
import runpy
import time
import unicodedata
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from glossing.igt import gloss_string_to_word_glosses

from scripts.audit_new_set import EVALUATOR_FILE, LANGUAGES, ROOT, TEST_FILE, count_forms, load_data
from scripts.compare_existing_set_hybrids import word_positions
from scripts.existing_set_data import sha256, text_key
from scripts.export_existing_set import template, validate_shape, write_csv
from scripts.rerank_qwen_mac import QWEN_REVISION
from scripts.run_existing_set import log, save_json

MODEL = "Qwen/Qwen3-8B"
MODEL_PATH = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots" / QWEN_REVISION
SYSTEM = ("You annotate interlinear glossed text. Output exactly one English gloss group for the marked source "
          "word. Include the lexical meaning and grammatical morphemes in source order. Use short English "
          "lexical glosses, uppercase grammatical tags, hyphens between morphemes, and dots within one label. "
          "Follow the annotations in any examples. Output the gloss group alone, without spaces or explanation.")
MUKRI_NOTE = ("Mukri person markers include mobile clitics and verb suffixes. Some adpositions realize their "
              "pronominal complement as a person clitic in the present, or as a verbal suffix in the past.")
MUKRI_SOURCE = "https://uu.diva-portal.org/smash/get/diva2%3A641228/FULLTEXT01.pdf#page=191"
MAX_PROMPT = 896
MAX_NEW_TOKENS = 24
EXAMPLES = 2


def form_key(word):
    return unicodedata.normalize("NFC", word).casefold()


def char_features(text):
    letters = f"^{text_key(text)}$"
    return frozenset(letters[i:i + 3] for i in range(len(letters) - 2))


def example_text(row):
    source = " ".join(row["transcription"].split())
    gloss = " ".join(row["glosses"].split())
    segment = " ".join((row.get("segmentation") or "").split())
    translation = " ".join((row.get("translation") or "").split())
    value = f"Source: {source}\nEnglish: {translation}\n"
    if segment:
        value += f"Segments: {segment}\n"
    return value + f"Glosses: {gloss}"


class Examples:
    def __init__(self, train, dev):
        self.by_language = defaultdict(list)
        for row in train:
            example = example_text(row)
            if len(example) <= 650:
                self.by_language[row["glottocode"]].append((
                    text_key(row["transcription"]), char_features(row["transcription"]), example,
                ))
        # Organizers supplied separate calibration sentences for these two languages.
        self.calibration = defaultdict(list)
        for row in dev:
            if row["glottocode"] in {"even1260", "mukr1239"}:
                self.calibration[row["glottocode"]].append((text_key(row["transcription"]), example_text(row)))

    def shortlist(self, row):
        language = row["glottocode"]
        query = char_features(row["transcription"])
        key = text_key(row["transcription"])
        scores = []
        for doc_key, features, example in self.by_language[language]:
            if doc_key != key:
                similarity = len(features & query) / max(1, len(features | query))
                scores.append((similarity, example, features))
        nearest = sorted(scores, key=lambda entry: (-entry[0], entry[1]))[:32]
        calibration = [example for other_key, example in self.calibration[language] if key != other_key]
        return nearest, calibration

    @staticmethod
    def pick(shortlist, word):
        nearest, calibration = shortlist
        features = char_features(word)
        ranked = sorted(nearest, key=lambda entry: (-(entry[0] + len(features & entry[2]) / max(1, len(features))),
                                                    entry[1]))
        return [*calibration, *(example for _, example, _ in ranked)][:EXAMPLES]


def make_prompt(row, words, index, examples):
    window = words[max(0, index - 16):index] + [f"<{words[index]}>"] + words[index + 1:index + 17]
    parts = [f"Language: {row['language']} ({row['glottocode']})"]
    if row["glottocode"] == "mukr1239":
        parts.append(f"Morphology note: {MUKRI_NOTE}")
    if examples:
        parts.append("Annotated examples:\n" + "\n\n".join(examples))
    parts.extend((f"Source with one marked word: {' '.join(window)}",
                  f"English translation: {row['translation'][:650]}",
                  f"Gloss only the marked word: {words[index]}"))
    return "\n\n".join(parts)


def glossary(forms):
    frequent, confident = {}, {}
    for lang, counts in forms.items():
        frequent[lang] = {word: min(options, key=lambda label: (-options[label], label))
                          for word, options in counts.items()}
        confident[lang] = {word: label for word, label in frequent[lang].items()
                           if counts[word][label] / counts[word].total() >= 0.8}
    return frequent, confident


def requests(rows, words_by_language, examples=None):
    frequent, confident = words_by_language
    outputs, prompts = [], []
    counts = {language: Counter() for language in LANGUAGES}
    for i, row in enumerate(rows):
        language = row["glottocode"]
        words = row["transcription"].split()
        predictions = words.copy()
        outputs.append(predictions)
        shortlist = examples.shortlist(row) if examples is not None else None
        for j in word_positions(words):
            word = words[j]
            key = form_key(word)
            predictions[j] = frequent[language].get(key, word)
            if key in confident[language]:
                counts[language]["dictionary"] += 1
                continue
            demonstrations = examples.pick(shortlist, word) if examples is not None else []
            counts[language]["requests"] += 1
            counts[language]["with_examples"] += bool(demonstrations)
            prompts.append((i, j, make_prompt(row, words, j, demonstrations)))
    return outputs, prompts, counts


def lookup_coverage(rows, lexicon):
    counts = {language: Counter() for language in LANGUAGES}
    for row in rows:
        language = row["glottocode"]
        words = row["transcription"].split()
        positions = word_positions(words)
        covered = sum(form_key(words[j]) in lexicon[language] for j in positions)
        counts[language].update(dictionary=covered, surface_fallback=len(positions) - covered)
    return counts


def parse_answer(text):
    answer = text.strip().strip("`").strip()
    if not answer or any(char.isspace() for char in answer) or len(answer) > 96:
        return None
    if len(gloss_string_to_word_glosses(answer)) != 1:
        return None
    return answer


class Generator:
    def __init__(self, minutes, batch_size):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is required")
        torch.set_num_threads(2)
        torch.mps.set_per_process_memory_fraction(0.70)
        self.torch = torch
        self.batch_size = batch_size
        self.deadline = time.monotonic() + 60 * minutes
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, padding_side="left", local_files_only=True)
        log(f"Loading {MODEL} in BF16 on Apple MPS")
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map={"": "mps"},
        ).eval()
        self.peak_bytes = torch.mps.driver_allocated_memory()

    def encode(self, prompt):
        thread = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        return self.tokenizer.apply_chat_template(thread, add_generation_prompt=True, enable_thinking=False,
                                                  truncation=True, max_length=MAX_PROMPT)["input_ids"]

    def predict(self, rows, words_by_language, examples, phase, directory):
        outputs, drafts, counts = requests(rows, words_by_language, examples)
        encoded = [(i, j, self.encode(prompt)) for i, j, prompt in drafts]
        encoded.sort(key=lambda item: len(item[2]))
        accepted = 0
        log(f"{phase}: {len(rows)} rows, {len(encoded)} word prompts")
        with self.torch.inference_mode():
            for offset in range(0, len(encoded), self.batch_size):
                if time.monotonic() >= self.deadline:
                    raise TimeoutError(f"{phase} reached the local wall-clock limit")
                batch = encoded[offset:offset + self.batch_size]
                batch_input = self.tokenizer.pad({"input_ids": [ids for _, _, ids in batch]}, padding=True,
                                                 return_attention_mask=True, return_tensors="pt").to("mps")
                generated = self.model.generate(**batch_input, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                tail = generated[:, batch_input.input_ids.shape[1]:].cpu()
                self.peak_bytes = max(self.peak_bytes, self.torch.mps.driver_allocated_memory())
                texts = self.tokenizer.batch_decode(tail, skip_special_tokens=True)
                for (i, j, _), answer_ids, answer in zip(batch, tail.tolist(), texts, strict=True):
                    record = counts[rows[i]["glottocode"]]
                    gloss = parse_answer(answer) if self.tokenizer.eos_token_id in answer_ids else None
                    if gloss:
                        record["accepted"] += 1
                        record["copied_surface"] += gloss == rows[i]["transcription"].split()[j]
                        outputs[i][j] = gloss
                        accepted += 1
                    else:
                        record["fallback"] += 1
                done = offset + len(batch)
                if offset % (self.batch_size * 10) == 0 or done == len(encoded):
                    save_json(directory / "status.json", {"phase": phase, "completed": done, "total": len(encoded),
                                                           "accepted": accepted, "peak_gib": self.peak_bytes / 2**30})
                    log(f"{phase}: {done}/{len(encoded)} prompts, {accepted} accepted, peak {self.peak_bytes / 2**30:.2f} GiB")
        return [" ".join(glosses) for glosses in outputs], counts


def evaluate(rows, predictions, *, languages=LANGUAGES):
    scorer = runpy.run_path(str(EVALUATOR_FILE))["evaluate_gloss_list"]
    grouped = defaultdict(lambda: ([], []))
    for row, answer in zip(rows, predictions, strict=True):
        guesses, references = grouped[row["glottocode"]]
        guesses.append(answer)
        references.append(row["glosses"])
    scores = {}
    for language in languages:
        guesses, references = grouped[language]
        record = scorer(guesses, references)
        scores[language] = {"rows": len(references), **{key: value["micro"] if isinstance(value, dict) else value
                                                       for key, value in record.items()}}
    return {"macro_mer": mean(row["MER"] for row in scores.values()),
            "macro_word_accuracy": mean(row["Word accuracy"] for row in scores.values()),
            "macro_morpheme_accuracy": mean(row["Morpheme accuracy"] for row in scores.values()), "languages": scores}


def package_predictions(directory, rows, predictions):
    import csv

    encoding, newline, fields, source = template(TEST_FILE)
    if rows != source or len({(row["glottocode"], row["id"]) for row in rows}) != 781:
        raise ValueError("The held-out input changed or contains duplicate identifiers")
    for row, glosses in zip(rows, predictions, strict=True):
        if len(row["transcription"].split()) != len(glosses.split()):
            raise ValueError(f"Word-group alignment failed for {row['id']}")
    answer = directory / "predictions.csv"
    write_csv(answer, encoding, newline, fields, rows, predictions)
    archive = directory / "new_set_submission.zip"
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as package:
        package.write(answer, "predictions.csv")
    with ZipFile(archive) as package:
        if package.namelist() != ["predictions.csv"] or package.testzip() is not None:
            raise ValueError("Invalid ZIP structure")
        with io.TextIOWrapper(package.open("predictions.csv"), encoding=encoding, newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            validate_shape(fields, rows, reader.fieldnames, list(reader))
    return {path.name: sha256(path) for path in (answer, archive)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--minutes", type=int, default=75)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if min(args.minutes, args.batch_size) < 1 or not directory.is_relative_to(ROOT / "experiments"):
        parser.error("Use positive limits and a new directory under experiments")
    directory.mkdir()
    started = time.monotonic()
    dev, test, train, _, files = load_data()
    inputs = {str(path.relative_to(ROOT)): sha256(path) for path in files}
    audited = json.loads((ROOT / "experiments/new-set-audit-20261209.json").read_text())
    if inputs != audited["input_sha256"]:
        raise ValueError("Current inputs differ from the new_set data audit")
    word_maps = glossary(count_forms(train))
    examples = Examples(train.values(), dev)
    base, _, _ = requests(dev, word_maps)
    metrics = {"lookup": evaluate(dev, [" ".join(row) for row in base])}
    if abs(metrics["lookup"]["macro_mer"] - audited["dev_macro_mer"]) > 1e-12:
        raise ValueError("Lookup did not reproduce the audited baseline")
    report = {"model": MODEL, "revision": QWEN_REVISION, "device": "mps", "dtype": "bfloat16",
              "versions": {name: version(name) for name in ("torch", "transformers", "glossing")},
              "settings": {"batch_size": args.batch_size, "max_prompt_tokens": MAX_PROMPT,
                           "max_new_tokens": MAX_NEW_TOKENS, "examples": EXAMPLES, "sampling": False,
                           "dictionary_min_agreement": 0.8, "mukri_grammar_source": MUKRI_SOURCE},
              "metrics": metrics, "input_sha256": inputs}
    save_json(directory / "dev-report.json", report)
    generator = Generator(args.minutes, args.batch_size)
    for policy, reference in (("qwen_no_examples", None), ("qwen_few_shot", examples)):
        predictions, counts = generator.predict(dev, word_maps, reference, policy, directory)
        metrics[policy] = evaluate(dev, predictions)
        metrics[policy]["generation"] = counts
        save_json(directory / f"{policy}-dev.json", predictions)
        save_json(directory / "dev-report.json", report)
        log(f"{policy} dev macro MER {metrics[policy]['macro_mer']:.6f}")
    selected = min(metrics, key=lambda name: metrics[name]["macro_mer"])
    report["selected"] = selected
    save_json(directory / "dev-report.json", report)
    if selected == "lookup":
        choices, _, _ = requests(test, word_maps)
        predictions = [" ".join(row) for row in choices]
        counts = lookup_coverage(test, word_maps[0])
    else:
        predictions, counts = generator.predict(test, word_maps, examples if selected == "qwen_few_shot" else None,
                                                "test_export", directory)
    if sha256(TEST_FILE) != inputs[str(TEST_FILE.relative_to(ROOT))]:
        raise ValueError("Official test template changed during the run")
    hashes = package_predictions(directory, test, predictions)
    save_json(directory / "manifest.json", {"selected_by_dev_mer": selected, "files_sha256": hashes,
                                            "test_rows": len(test), "languages": Counter(r["glottocode"] for r in test),
                                            "dev_model": {"name": MODEL, "revision": QWEN_REVISION},
                                            "export_model": MODEL if selected != "lookup" else None, "generation": counts,
                                            "sampled_peak_mps_driver_gib": generator.peak_bytes / 2**30,
                                            "elapsed_seconds": time.monotonic() - started})
    save_json(directory / "status.json", {"phase": "completed", "selected": selected})
    log(f"Verified CSV and ZIP for {len(test)} rows using {selected}")


if __name__ == "__main__":
    main()
