"""Compare Gitksan train-only morpheme proposals with the archived ensemble on dev."""

import argparse
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.compare_byt5_mac import metrics
from scripts.existing_set_data import corpus_rows, sha256, text_key
from scripts.mac_decode_ablation import MacInference, REFINEMENT, ROOT, SMALL, aligned_glosses, load_dev
from scripts.run_existing_set import log, save_json

GITKSAN = "gitx1241"
ADAPTER = ROOT / "experiments/mac-series-20261208/local-small"
EDGE_PUNCTUATION = ',.!?;:…«»“”„"()[]{}'
BOUNDARIES = str.maketrans("", "", "-=")
MAX_PIECES = 6
MAX_CANDIDATES = 8


@dataclass(frozen=True)
class Candidate:
    gloss: str
    segments: tuple[str, ...]
    train_score: float


def surface_key(value):
    # Preserve the Gitksan apostrophes and diacritics.
    return unicodedata.normalize("NFC", value.strip(EDGE_PUNCTUATION)).casefold().translate(BOUNDARIES)


def aligned_analyses(data):
    allowed = set()
    for example in data.target:
        if example.lang == GITKSAN:
            source, _, translation = example.prompt.removeprefix(f"gloss {GITKSAN}: ").partition("\ntranslation: ")
            allowed.add((source, example.target, translation))
    train = ROOT / data.manifest["train"]["path"]
    columns = ["glottocode", "transcription", "segmentation", "glosses", "translation"]
    remaining = allowed.copy()
    analyses = []
    used_sentences = 0
    for row in corpus_rows(train, columns):
        if row["glottocode"] != GITKSAN:
            continue
        source, gold, translation = ((row[key] or "").strip() for key in ("transcription", "glosses", "translation"))
        key = source, gold, translation
        if key not in remaining:
            continue
        remaining.remove(key)
        words = [word for word in source.split() if text_key(word)]
        segments = [item for item in (row["segmentation"] or "").split() if text_key(item)]
        glosses = gloss_string_to_word_glosses(gold)
        if len(words) != len(segments) or len(words) != len(glosses):
            continue
        count_before = len(analyses)
        for word, word_segments, gloss in zip(words, segments, glosses, strict=True):
            parts = tuple(surface_key(item) for item in re.split(r"[-=]", word_segments))
            divided = re.split(r"([-=])", gloss)
            labels, boundaries = tuple(divided[::2]), tuple(divided[1::2])
            if len(parts) == len(labels) <= MAX_PIECES and all(parts) and all(labels) and "".join(parts) == surface_key(word):
                analyses.append((parts, labels, boundaries))
        used_sentences += len(analyses) > count_before
    if remaining:
        raise ValueError("Some audited Gitksan examples could not be matched to the train shard")
    return analyses, {"audited_sentences": len(allowed), "sentences_with_aligned_words": used_sentences,
                     "aligned_words": len(analyses)}


def slot(index, length):
    if length == 1:
        return "whole"
    if index == 0:
        return "initial"
    if index == length - 1:
        return "final"
    return "medial"


def lexicon(analyses):
    stems, grammatical = defaultdict(Counter), defaultdict(Counter)
    patterns = Counter()
    for pieces, labels, boundaries in analyses:
        roles = tuple(label if label.isupper() else "*" for label in labels)
        patterns[(roles, boundaries)] += 1
        for index, (piece, label, role) in enumerate(zip(pieces, labels, roles, strict=True)):
            counts = stems[piece] if role == "*" else grammatical[(slot(index, len(pieces)), piece)]
            counts[label] += 1
    return stems, grammatical, {pattern: count for pattern, count in patterns.items() if len(pattern[0]) > 1}


def proposals(word, stems, grammatical, patterns):
    surface = surface_key(word)
    best = {}
    for (roles, boundaries), support in sorted(patterns.items()):
        length = len(roles)

        @lru_cache(maxsize=None)
        def parse(index, start):
            if index == length:
                return [(0.0, (), ())] if start == len(surface) else []
            role = roles[index]
            ending = len(surface) - length + index + 1
            matches = []
            for end in range(start + 1, ending + 1):
                piece = surface[start:end]
                counts = stems.get(piece) if role == "*" else grammatical.get((slot(index, length), piece))
                if not counts or (role != "*" and role not in counts):
                    continue
                labels = counts if role == "*" else (role,)
                suffixes = parse(index + 1, end)
                for label in labels:
                    cost = math.log(counts[label] / counts.total())
                    matches.extend((cost + score, (piece, *parts), (label, *tail)) for score, parts, tail in suffixes)
            return sorted(matches, reverse=True)[:MAX_CANDIDATES]

        for score, pieces, labels in parse(0, 0):
            gloss = labels[0] + "".join(boundary + label for boundary, label in zip(boundaries, labels[1:], strict=True))
            score += 0.2 * math.log1p(support) - 0.25 * length
            if gloss not in best or score > best[gloss].train_score:
                best[gloss] = Candidate(gloss, pieces, score)
    return sorted(best.values(), key=lambda option: (-option.train_score, option.gloss))[:MAX_CANDIDATES]


def select_ranked(directory, unknown, candidates, pools, baseline, *, adapter=ADAPTER, base=SMALL):
    ranked = baseline.copy()
    indices = [i for i in candidates if any(option.gloss not in pools[i] for option in candidates[i])]
    if not indices:
        return ranked, {}
    reduced = [list(dict.fromkeys([*pools[i], *(option.gloss for option in candidates[i])])) for i in indices]
    inference = MacInference(directory, minutes=10, base=base)
    model = inference.model(adapter)
    scores = inference.score(model, [unknown[i][3] for i in indices], reduced, "gitksan_morphemes")
    del model
    inference.clean()
    for i, values in zip(indices, scores, strict=True):
        best = max(values, key=values.get)
        if values[best] > max(values[word] for word in pools[i]):
            ranked[i] = best
    return ranked, dict(zip(indices, scores, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New experiment directory under experiments")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not directory.is_relative_to(ROOT / "experiments"):
        parser.error("Use a new directory under experiments")
    directory.mkdir()
    started = time.monotonic()
    data, fixed, unknown, baseline, pools, original, _ = load_dev()
    analyses, train_stats = aligned_analyses(data)
    stems, grammatical, patterns = lexicon(analyses)
    indices = [i for i, (_, (row, _), _, _) in enumerate(unknown) if data.dev[row]["glottocode"] == GITKSAN]
    candidates = {i: proposals(unknown[i][2], stems, grammatical, patterns) for i in indices}
    if any("".join(option.segments) != surface_key(unknown[i][2]) for i, options in candidates.items() for option in options):
        raise ValueError("Candidate segments must reconstruct the original word")
    log(f"Gitksan: {len(indices)} dictionary misses, {sum(map(bool, candidates.values()))} with an exact parse")

    unique = baseline.copy()
    for i, options in candidates.items():
        if len(options) == 1:
            unique[i] = options[0].gloss
    ranked, scores = select_ranked(directory, unknown, candidates, pools, baseline)
    choices = {"ensemble": baseline, "unique_morphology": unique, "small_byt5_rerank": ranked}
    results = {"ensemble": original, **{name: metrics(data, fixed, unknown, answers)
                                        for name, answers in choices.items() if name != "ensemble"}}
    recall = Counter()
    for i, language, gold in aligned_glosses(data, unknown):
        if language == GITKSAN:
            recall["scorable"] += 1
            old = pools[i]
            new = old + [option.gloss for option in candidates[i]]
            recall["old_pool"] += any(gloss_string_to_word_glosses(value) == gold for value in old)
            recall["expanded_pool"] += any(gloss_string_to_word_glosses(value) == gold for value in new)
    positions = [entry[1] for entry in unknown]
    save_json(directory / "dev-predictions.json", {
        "gitksan_dev_indices": [i for i, row in enumerate(data.dev) if row["glottocode"] == GITKSAN],
        "answers": choices,
        "candidate_pools": {i: {"dev_position": positions[i], "before": pools[i], "morphology": [asdict(x) for x in options],
                                "reranker_scores": scores.get(i, {})} for i, options in candidates.items()},
    })
    save_json(directory / "report.json", {
        "scope": "official existing_set dev, Gitksan positions outside both fixed lexicons",
        "data_sha256": {name: data.manifest[name]["sha256"] for name in ("official_dev", "evaluator", "train")},
        "archived_choices_sha256": sha256(REFINEMENT / "dev-word-choices.json"),
        "train": {**train_stats, "stem_forms": len(stems), "grammatical_position_forms": len(grammatical),
                  "multi_segment_patterns": len(patterns)},
        "search": {"max_candidates": MAX_CANDIDATES, "max_pieces": MAX_PIECES},
        "reranker": {"adapter": str(ADAPTER.relative_to(ROOT)), "sha256": sha256(ADAPTER / "adapter_model.safetensors"),
                     "device": "mps", "scored_positions": len(scores),
                     "rule": "Accept a new candidate only if the local ByT5-small scores it higher than every old candidate"},
        "coverage": {"dictionary_misses": len(indices), "positions_with_morphology": sum(map(bool, candidates.values())),
                     "candidate_recall": recall},
        "changes": {name: sum(a != b for a, b in zip(baseline, answers, strict=True)) for name, answers in choices.items()},
        "metrics": results, "elapsed_seconds": round(time.monotonic() - started, 3),
    })
    save_json(directory / "status.json", {"state": "completed", "device": "mps", "scored_positions": len(scores)})
    for name, result in results.items():
        log(f"{name}: Gitksan MER {result['languages'][GITKSAN]['MER']:.6f}; macro MER {result['macro_mer']:.6f}")


if __name__ == "__main__":
    main()
