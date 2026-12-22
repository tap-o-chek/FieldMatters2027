"""Resume downloads of pinned public model weights and verify file hashes."""

import argparse
import hashlib
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError
from urllib.request import Request, urlopen

from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

from scripts.compare_byt5_mac import MODELS, ROOT, WEIGHT_HASHES
from scripts.run_existing_set import log

REPOSITORIES = {
    "byt5-base": ("google/byt5-base", MODELS["base"], ".byt5-cache"),
    "xlmr-base": ("FacebookAI/xlm-roberta-base", None, ".mac-models"),
    "qwen35": ("Qwen/Qwen3.5-4B", None, ".mac-models"),
    "polygloss": ("lecslab/polygloss-byt5-interleaved-2025-12-28", "fdc4b2a161be98ba5302f0e204404e56297cffd4", ".mac-models"),
    "glosslm": ("lecslab/glosslm", "3b35b58c4d81f21653f8b36e195bc2571eecc582", ".mac-models"),
}
GLOSSLM_WEIGHT_SHA256 = "a9052e0a5f9c56045043797a67c05b4a6cd07384eec43f509be70abd34d3355c"
CONFIGS = {"config.json", "generation_config.json", "tokenizer_config.json", "special_tokens_map.json",
           "added_tokens.json",
           "tokenizer.json", "sentencepiece.bpe.model", "vocab.json", "merges.txt",
           "model.safetensors.index.json", "chat_template.jinja", "preprocessor_config.json"}
MIB = 1024**2


def file_digest(path, etag):
    digest = hashlib.sha256() if len(etag) == 64 else hashlib.sha1()
    if len(etag) == 40:
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(4 * MIB), b""):
            digest.update(data)
    return digest.hexdigest()


def download(repository, model, revision, filename):
    target = model / "snapshots" / revision / filename
    url = hf_hub_url(repository, filename, revision=revision)
    meta = get_hf_file_metadata(url, token=False, timeout=30)
    size, etag = meta.size, meta.etag
    if size is None or not etag or len(etag) not in (40, 64):
        raise ValueError(f"Hub did not provide a size and digest for {filename}")
    if repository == "google/byt5-base" and filename == "pytorch_model.bin" and etag != WEIGHT_HASHES["base"]:
        raise ValueError("Unexpected ByT5-base digest")
    if repository == "lecslab/glosslm" and filename == "model.safetensors" and etag != GLOSSLM_WEIGHT_SHA256:
        raise ValueError("Unexpected GlossLM digest")
    if target.is_file() and target.stat().st_size == size and file_digest(target, etag) == etag:
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    if not part.exists():
        existing = [p for p in (model / "blobs").glob(f"{etag}*.incomplete") if p.stat().st_size <= size]
        if existing:
            shutil.copyfile(max(existing, key=lambda p: p.stat().st_size), part)
        else:
            part.touch()
    stagnant = 0
    while (start := part.stat().st_size) < size:
        end = min(size - 1, start + 32 * MIB - 1)
        request = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                                        "User-Agent": "Mozilla/5.0"})
        try:
            with urlopen(request, timeout=30) as response, part.open("ab") as stream:
                expected = f"bytes {start}-{end}/{size}"
                if response.status == 206 and response.headers.get("Content-Range") == expected:
                    pass
                elif response.status != 200 or start != 0 or end != size - 1:
                    raise ValueError(f"Unexpected HTTP response for a range of {filename}")
                for block in iter(lambda: response.read1(256 * 1024), b""):
                    stream.write(block)
        except (URLError, OSError) as error:
            log(f"{repository}/{filename}: {type(error).__name__}; resuming from the file on disk")
        progress = part.stat().st_size
        stagnant = stagnant + 1 if progress == start else 0
        if stagnant >= 8 or progress > size:
            raise OSError(f"Cannot resume {repository}/{filename} at {progress} bytes")
        if progress == size or progress // (32 * MIB) > start // (32 * MIB):
            log(f"{repository}/{filename}: {progress / MIB:.0f}/{size / MIB:.0f} MiB")
        if stagnant:
            time.sleep(min(30, 2**stagnant))
    if file_digest(part, etag) != etag or part.stat().st_size != size:
        raise ValueError(f"Digest mismatch for {repository}/{filename}")
    os.replace(part, target)


def fetch(name):
    repository, revision, cache = REPOSITORIES[name]
    info = HfApi().model_info(repository, revision=revision, token=False)
    files = {f.rfilename for f in info.siblings}
    weights = sorted(f for f in files if f.endswith(".safetensors") and "/" not in f) or ["pytorch_model.bin"]
    model = ROOT / "experiments" / cache / ("models--" + repository.replace("/", "--"))
    log(f"Fetching {repository} revision {info.sha}")
    for filename in sorted(CONFIGS & files):
        download(repository, model, info.sha, filename)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda filename: download(repository, model, info.sha, filename), weights))
    ready = model / "experiment-ready"
    ready.write_text(info.sha + "\n")
    log(f"Ready {repository} {info.sha}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=REPOSITORIES)
    for name in parser.parse_args().models:
        fetch(name)
