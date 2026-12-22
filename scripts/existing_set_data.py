"""Read-only data preparation and dev evaluation for the Field Matters CLI."""

import csv
import hashlib
import random
import runpy
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

LANGUAGES = ("gitx1241", "lezg1247", "natu1246", "nyan1302", "ainu1240")
TEXT_COLUMNS = ("id", "source", "glottocode", "transcription")
MAX_INPUT = 512
MAX_TARGET = 512


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def text_key(text):
    return "".join(
        char for char in unicodedata.normalize("NFC", text or "").casefold()
        if unicodedata.category(char)[0] in "LMN"
    )


def archive_key(row):
    if row["glottocode"] == "ainu1240" and row["source"] in {"wav2gloss", "fieldwork"}:
        if row["id"]:
            return (row["glottocode"], row["id"])
    return None


def corpus_rows(path, columns):
    import pyarrow.parquet as parquet

    reader = parquet.ParquetFile(path)
    for batch in reader.iter_batches(batch_size=2048, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def sentence_prompt(row):
    text = f"gloss {row['glottocode']}: {row['transcription']}"
    if translation := (row.get("translation") or "").strip():
        text += f"\ntranslation: {translation}"
    return text


def word_prompt(row, left, word, right):
    text = f"gloss word {row['glottocode']}: {left} <{word}> {right}"
    if translation := (row.get("translation") or "").strip():
        text += f"\ntranslation: {translation}"
    return text


def eligible(prompt, answer):
    return len(prompt.encode()) < MAX_INPUT and len(answer.encode()) < MAX_TARGET


@dataclass(frozen=True, slots=True)
class Example:
    prompt: str
    target: str
    lang: str


@dataclass(slots=True)
class Data:
    target: list[Example]
    broad: list[Example]
    word: list[Example]
    dev: list[dict]
    lexicon: dict
    evaluator: object
    manifest: dict


def prepare(root: Path, broad_limit: int, seed: int) -> Data:
    official = root / "data/ST2027-main"
    if not official.is_dir():
        official = root / "ST2027-main"
    dev_file = official / "data/phase_1/st_phase_1_dev.csv"
    test_file = official / "data/phase_3/existing_set/existing_set_test.csv"
    evaluator_file = official / "evaluation.py"
    corpus = root / "data/polygloss-corpus/data"
    shards = {split: corpus / f"{split}-00000-of-00001.parquet" for split in ("train", "dev", "test")}
    files = {"official_dev": dev_file, "official_test": test_file, "evaluator": evaluator_file, **shards}
    manifest = {name: {"path": str(path.relative_to(root)), "sha256": sha256(path)}
                for name, path in files.items()}
    dev = read_csv(dev_file)
    test = read_csv(test_file)
    assert len(dev) == 631 and set(row["glottocode"] for row in dev) == set(LANGUAGES)
    assert all(row["glosses"].strip() for row in dev)
    assert len(test) == 1025 and all(not row["glosses"] and not row["segmentation"] for row in test)
    official_keys = {text_key(row["transcription"]) for row in dev + test}
    heldout_keys, heldout_ids = set(), set()

    def block(row):
        heldout_keys.add((row["glottocode"], text_key(row["transcription"])))
        if value := archive_key(row):
            heldout_ids.add(value)

    for row in dev + test:
        block(row)
    for path in (shards["dev"], shards["test"]):
        for row in corpus_rows(path, list(TEXT_COLUMNS)):
            block(row)

    target, broad, words = [], [], []
    lexicon = defaultdict(lambda: defaultdict(Counter))
    audited = Counter()
    broad_sources = Counter()
    seen = set()
    rng = random.Random(seed)
    for row in corpus_rows(shards["train"], [*TEXT_COLUMNS, "glosses", "translation"]):
        lang = row["glottocode"]
        raw = (row["transcription"] or "").strip()
        gold = (row["glosses"] or "").strip()
        key = (lang, text_key(raw))
        if not lang or not raw or not gold or not key[1] or not row["id"] or not row["source"]:
            continue
        if key in heldout_keys or archive_key(row) in heldout_ids:
            audited["held_out_removed"] += 1
            continue
        if key in seen:
            audited["duplicate_removed"] += 1
            continue
        seen.add(key)
        prompt = sentence_prompt(row)
        if lang not in LANGUAGES:
            # Exclude the shared-task source from broad training and catch aliased official texts.
            if row["source"] == "sigmorphon_st" or key[1] in official_keys or not eligible(prompt, gold):
                continue
            audited["broad_eligible"] += 1
            index = rng.randrange(audited["broad_eligible"])
            item = (Example(prompt, gold, lang), row["source"])
            if len(broad) < broad_limit:
                broad.append(item)
            elif index < broad_limit:
                broad[index] = item
            continue
        audited[f"target:{lang}"] += 1
        if eligible(prompt, gold):
            target.append(Example(prompt, gold, lang))
        tokens, groups = raw.split(), gold.split()
        if len(tokens) != len(groups):
            continue
        for i, (token, group) in enumerate(zip(tokens, groups, strict=True)):
            lexicon[lang][unicodedata.normalize("NFC", token).casefold()][group] += 1
            prompt = word_prompt(row, " ".join(tokens[:i]), token, " ".join(tokens[i + 1:]))
            if eligible(prompt, group) and len(group.encode()) < 96:
                words.append(Example(prompt, group, lang))
    for _, source in broad:
        broad_sources[source] += 1
    simple_lexicon = {lang: {word: min(counts, key=lambda x: (-counts[x], x))
                              for word, counts in forms.items()}
                      for lang, forms in lexicon.items()}
    assert set(x.lang for x in target) == set(LANGUAGES) and set(simple_lexicon) == set(LANGUAGES)
    manifest.update(audit=dict(audited), broad_sources=dict(broad_sources), seed=seed,
                    target_train=len(target), broad_train=len(broad), word_train=len(words))
    return Data(target, [item for item, _ in broad], words, dev, simple_lexicon,
                runpy.run_path(str(evaluator_file))["evaluate_gloss_list"], manifest)


def known(lexicon, token):
    return lexicon.get(unicodedata.normalize("NFC", token).casefold())


def lookup(data):
    return [" ".join(known(data.lexicon[row["glottocode"]], w) or w
                     for w in row["transcription"].split()) for row in data.dev]


def evaluate(data, predictions):
    grouped = defaultdict(lambda: ([], []))
    for row, prediction in zip(data.dev, predictions, strict=True):
        assert prediction.strip()
        model, reference = grouped[row["glottocode"]]
        model.append(prediction)
        reference.append(row["glosses"])
    by_lang = {}
    for lang in LANGUAGES:
        predictions, gold = grouped[lang]
        metrics = data.evaluator(predictions, gold)
        for field in ("Morpheme accuracy", "Word accuracy"):
            if isinstance(metrics[field], dict):
                metrics[field] = metrics[field]["micro"]
        by_lang[lang] = {"rows": len(gold), **metrics}
    return {"macro_mer": mean(row["MER"] for row in by_lang.values()), "languages": by_lang}
