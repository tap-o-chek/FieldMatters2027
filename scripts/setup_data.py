"""Fetch or verify the pinned Field Matters input files."""

import argparse
import subprocess
import tempfile
import tomllib
from pathlib import Path

from scripts.existing_set_data import sha256

ROOT = Path(__file__).resolve().parents[1]


def verify(directory, checksums):
    for name, expected in checksums.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path.relative_to(ROOT)}")
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path.relative_to(ROOT)}")


def prepare_official(settings, check_only):
    directory = ROOT / settings["directory"]
    if directory.exists() or check_only:
        verify(directory, settings["sha256"])
        return

    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".st2027-") as temporary:
        checkout = Path(temporary) / "checkout"
        subprocess.run(["git", "clone", "--quiet", "--no-checkout", settings["repository"], str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--quiet", "--detach", settings["revision"]], check=True)
        verify(checkout, settings["sha256"])
        checkout.rename(directory)


def prepare_corpus(settings, check_only):
    directory = ROOT / settings["directory"]
    for name, expected in settings["sha256"].items():
        if not (directory / name).is_file() and not check_only:
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                repo_id=settings["repository"], repo_type="dataset", revision=settings["revision"],
                filename=name, local_dir=directory,
            )
        verify(directory, {name: expected})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local files without downloading anything.")
    args = parser.parse_args()
    with (ROOT / "config.toml").open("rb") as stream:
        config = tomllib.load(stream)
    prepare_official(config["official"], args.check)
    print(f"Verified {config['official']['directory']}")
    for settings in config["corpora"].values():
        prepare_corpus(settings, args.check)
        print(f"Verified {settings['directory']}")


if __name__ == "__main__":
    main()
