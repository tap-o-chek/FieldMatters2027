"""Rescore the same archived Gitksan candidate pools with the matched E4 adapters."""

import argparse
from pathlib import Path

from glossing.igt import gloss_string_to_word_glosses

from scripts.compare_byt5_mac import MODELS, WEIGHT_HASHES, metrics, model_paths
from scripts.evaluate_gitksan_morphology import ADAPTER, Candidate, GITKSAN, select_ranked
from scripts.existing_set_data import sha256
from scripts.export_existing_set_combined import GITKSAN_RUN
from scripts.mac_decode_ablation import REFINEMENT, ROOT, aligned_glosses, load_dev, read_json
from scripts.run_existing_set import log, save_json


def ranking_diagnostics(scores, candidates, unknown, gold):
    winners = {i: max(values, key=values.get) for i, values in scores.items()}
    morphology = {i: max((option.gloss for option in candidates[i]), key=values.get)
                  for i, values in scores.items() if i in gold}
    return {"source_copies_at_top": sum(answer == unknown[i][2] for i, answer in winners.items()),
            "pool_top1_scorable": len(morphology),
            "pool_top1_correct": sum(gloss_string_to_word_glosses(winners[i]) == gold[i] for i in morphology),
            "morphology_only_top1_correct": sum(gloss_string_to_word_glosses(answer) == gold[i]
                                                for i, answer in morphology.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New experiment directory under experiments")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not directory.is_relative_to(ROOT / "experiments"):
        parser.error("Use a new directory under experiments")
    directory.mkdir()

    data, fixed, unknown, baseline, pools, original, _ = load_dev()
    archive_file = GITKSAN_RUN / "dev-predictions.json"
    archive = read_json(archive_file)
    first = read_json(GITKSAN_RUN / "report.json")
    if archive["answers"]["ensemble"] != baseline or first["archived_choices_sha256"] != sha256(REFINEMENT / "dev-word-choices.json"):
        raise ValueError("The morphology archive and baseline were made with different predictions")
    if any(data.manifest[key]["sha256"] != digest for key, digest in first["data_sha256"].items()):
        raise ValueError("The dev or training inputs differ from the previous morphology run")
    candidates = {}
    for key, item in archive["candidate_pools"].items():
        i = int(key)
        row, _ = unknown[i][1]
        if item["dev_position"] != list(unknown[i][1]) or item["before"] != pools[i] or data.dev[row]["glottocode"] != GITKSAN:
            raise ValueError("An archived candidate pool differs from its dev position")
        candidates[i] = [Candidate(option["gloss"], tuple(option["segments"]), option["train_score"])
                         for option in item["morphology"]]

    trial = ROOT / "experiments/mac-series-20261208/e4"
    prior = read_json(trial / "report.json")
    adapters = {"small": ADAPTER, "base": trial / "base"}
    tasks = ("steps", "seed", "batch_size")
    for size, adapter in adapters.items():
        settings = read_json(adapter / "training.json")
        if settings != prior[size]["training"] or any(settings[key] != prior["small"]["training"][key] for key in tasks):
            raise ValueError("The Small and Base adapters must match the original paired E4 run")
    if sha256(ADAPTER / "adapter_model.safetensors") != first["reranker"]["sha256"]:
        raise ValueError("ByT5-small adapter differs from the previous morphology run")

    paths = model_paths(ROOT / "experiments/.byt5-cache", download=False)
    gold = {i: reference for i, lang, reference in aligned_glosses(data, unknown) if lang == GITKSAN}
    results, rank_scores = {}, {}
    for size in ("small", "base"):
        answers, scores = select_ranked(directory, unknown, candidates, pools, baseline,
                                        adapter=adapters[size], base=paths[size])
        results[size] = {"metrics": metrics(data, fixed, unknown, answers), "scored_positions": len(scores),
                         "selected_morphology": sum(a != b for a, b in zip(answers, baseline, strict=True)),
                         **ranking_diagnostics(scores, candidates, unknown, gold),
                         "adapter_sha256": sha256(adapters[size] / "adapter_model.safetensors"),
                         "base_sha256": WEIGHT_HASHES[size], "revision": MODELS[size]}
        rank_scores[size] = scores
        log(f"ByT5-{size}: {results[size]['selected_morphology']} new selections; Gitksan MER "
            f"{results[size]['metrics']['languages'][GITKSAN]['MER']:.6f}")
    if results["small"]["metrics"] != first["metrics"]["small_byt5_rerank"]:
        raise ValueError("ByT5-small rerun differs from the previous experiment")
    if rank_scores["small"].keys() != rank_scores["base"].keys() or any(
            options.keys() != rank_scores["base"][index].keys() for index, options in rank_scores["small"].items()):
        raise ValueError("Small and Base did not evaluate the same options")
    save_json(directory / "report.json", {"device": "mps", "dev_rows": len(data.dev),
                                          "candidate_archive_sha256": sha256(archive_file),
                                          "training_settings": {key: prior["small"]["training"][key] for key in tasks},
                                          "decision": first["reranker"]["rule"], "baseline": original,
                                          "results": results, "scores": rank_scores})
    save_json(directory / "status.json", {"state": "completed", "models": list(results)})


if __name__ == "__main__":
    main()
