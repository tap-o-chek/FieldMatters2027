"""Copy selected LoRA adapters into a minimal public model repository."""

import argparse
import json
import shutil
from pathlib import Path

from scripts.compare_byt5_mac import MODELS, ROOT
from scripts.existing_set_data import sha256
from scripts.mac_decode_ablation import read_json

BASE_MODEL = "google/byt5-base"
BASE_REVISION = MODELS["base"]
SOURCE = ROOT / "experiments"
NEW_SET = SOURCE / "new-set-matched-clean-20261211"
DESTINATION = ROOT / "publication"


def stage(source, digest, destination):
    weights = source / "adapter_model.safetensors"
    if sha256(weights) != digest:
        raise ValueError(f"Adapter differs from the verified report: {source}")
    config = read_json(source / "adapter_config.json")
    base = config["base_model_name_or_path"]
    if base != BASE_MODEL and (BASE_REVISION not in base or "models--google--byt5-base" not in base):
        raise ValueError(f"Unknown base model in {source}")
    config.update(base_model_name_or_path=BASE_MODEL, revision=BASE_REVISION)
    destination.mkdir(exist_ok=True)
    output_weights = destination / weights.name
    output_config = destination / "adapter_config.json"
    encoded = json.dumps(config, indent=2, sort_keys=True) + "\n"
    if output_weights.exists():
        if sha256(output_weights) != digest:
            raise ValueError(f"Existing staged weights differ: {output_weights}")
    else:
        with weights.open("rb") as inp, output_weights.open("xb") as out:
            shutil.copyfileobj(inp, out)
    if output_config.exists():
        if output_config.read_text() != encoded:
            raise ValueError(f"Existing staged configuration differs: {output_config}")
    else:
        with output_config.open("x", encoding="utf-8") as out:
            out.write(encoded)
    print(destination.relative_to(ROOT), digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing", type=Path)
    parser.add_argument("--japhug", type=Path)
    args = parser.parse_args()
    report = read_json(NEW_SET / "report.json")
    DESTINATION.mkdir(exist_ok=True)
    stage(NEW_SET / "balanced-adapter", report["training"]["balanced"]["adapter_sha256"],
          DESTINATION / "new-set-balanced")
    stage(NEW_SET / "mukr1239", report["training"]["mukr1239"]["adapter_sha256"], DESTINATION / "new-set-mukri")
    for label, run in (("existing-set", args.existing), ("new-set-japhug", args.japhug)):
        if run:
            result = read_json(run / "report.json")
            stage(run / "adapter", result["adapter_sha256"], DESTINATION / label)


if __name__ == "__main__":
    main()
