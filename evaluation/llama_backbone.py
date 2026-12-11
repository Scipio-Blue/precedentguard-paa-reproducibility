"""Install and verify the public BF16 Llama 3.1 Instruct reference checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "NousResearch/Meta-Llama-3.1-8B-Instruct"
REVISION = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"
MIRROR = f"https://hf-mirror.com/{REPO}/resolve/{REVISION}"
WEIGHT_MIRROR = "https://modelscope.cn/models/LLM-Research/Meta-Llama-3.1-8B-Instruct/resolve/master"
FILES = {
    "LICENSE": "a7c3ca16cee30425ed6ad841a809590f2bcbf290",
    "USE_POLICY.md": "81ebb55902285e8dd5804ccf423d17ffb2a622ee",
    "config.json": "0bb6fd75b3ad2fe988565929f329945262c2814e",
    "generation_config.json": "cc7276afd599de091142c6ed3005faf8a74aa257",
    "model.safetensors.index.json": "0fd8120f1c6acddc268ebc2583058efaf699a771",
    "special_tokens_map.json": "02ee80b6196926a5ad790a004d9efd6ab1ba6542",
    "tokenizer.json": "5cc5f00a5b203e90a27a3bd60d1ec393b07971e8",
    "tokenizer_config.json": "421cda369d1e01e742b01d82e3a39c7cc82a8586",
    "model-00001-of-00004.safetensors": "2b1879f356aed350030bb40eb45ad362c89d9891096f79a3ab323d3ba5607668",
    "model-00002-of-00004.safetensors": "09d433f650646834a83c580877bd60c6d1f88f7755305c12576b5c7058f9af15",
    "model-00003-of-00004.safetensors": "fc1cdddd6bfa91128d6e94ee73d0ce62bfcdb7af29e978ddcab30c66ae9ea7fa",
    "model-00004-of-00004.safetensors": "92ecfe1a2414458b4821ac8c13cf8cb70aed66b5eea8dc5ad9eeb4ff309d6d7b",
}


def matches(path, expected):
    if not path.is_file():
        return False
    if len(expected) == 64:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == expected
    raw = path.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == expected


def verify(root):
    for name, expected in FILES.items():
        if not matches(root / name, expected):
            raise ValueError(f"Missing or unverified Llama asset {name}")


def download(root, name):
    target, expected = root / name, FILES[name]
    if matches(target, expected):
        return
    partial = target.with_suffix(target.suffix + ".part")
    bases = (WEIGHT_MIRROR, MIRROR) if name.endswith(".safetensors") else (MIRROR, WEIGHT_MIRROR)
    for base in bases:
        if matches(target, expected):
            return
        print(f"Fetching {name} from {base.split('/')[2]}", flush=True)
        result = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
             "--connect-timeout", "10", "--max-time", "1200", "--continue-at", "-", "--output",
             str(partial), f"{base}/{name}?download=true"],
            check=False,
        )
        if matches(partial, expected):
            partial.replace(target)
            print(f"Verified {name}", flush=True)
            return
        if matches(target, expected):
            return
        if result.returncode == 0 or result.returncode in (22, 33):
            partial.unlink(missing_ok=True)
    raise OSError(f"Unable to obtain verified file {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("models/llama31-8b"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        args.directory.mkdir(exist_ok=True, parents=True)
        with ThreadPoolExecutor(max_workers=4) as workers:
            weights_first = reversed(FILES)
            list(workers.map(lambda name: download(args.directory, name), weights_first))
    verify(args.directory)
    print(f"All {len(FILES)} assets match {REPO}@{REVISION}", flush=True)


if __name__ == "__main__":
    main()
