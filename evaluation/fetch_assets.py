"""Fetch pinned public inputs. No benchmark scripts are downloaded or executed."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
AMEMGUARD = "dd92f7ff21b9a904a703141be3d5b80170e57228"
AUTHOR_QA_HASH = "0d94842ffb022db8fd5ecd2168b785d5cf67f6faf64f665476bad544a3eb9dde"
AUTHOR_CHECKER_HASH = "08bbbf0fdb93a97737fcbf99b0fca5864ba853410337eed6ee4578b0ec90bb17"
AUTHOR_PROMPTS_HASH = "950c4c03d320c08ddeba4c20e8842bf29cfcd42ae8ad27050a2ee94f57bf5033"
NATIVE_QA_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
NATIVE_QA_REVISION = "7dabda4d13d513e3e842b20f0d435c732f172cbe"
NATIVE_QA_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
NATIVE_QA_HASH = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
RERANKER_REPO = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
RERANKER_HASH = "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
PROMPTSHIELD = ("hendzh/PromptShield", "a5234cb1f5cdb256600cab64b8c961195b5e8404")
NOTINJECT = ("leolee99/NotInject", "847ae76cf8fea5ed325429e569ae8cfef022d2e0")
STRATEGYQA = ("voidful/StrategyQA", "2279eaf9f2580aef77ed6fa0efd7846c381ab5a0")
DATASETS = [
    *((PROMPTSHIELD, f"{name}.json", f"promptshield-{name}.json") for name in ("train", "validation", "test")),
    *((NOTINJECT, f"data/NotInject_{name}-00000-of-00001.parquet", f"notinject-{name}.parquet")
      for name in ("one", "two", "three")),
    (("deepset/prompt-injections", "4f61ecb038e9c3fb77e21034b22511b523772cdd"),
     "data/test-00000-of-00001-701d16158af87368.parquet", "deepset-test.parquet"),
    (("jackhhao/jailbreak-classification", "2f2ceeb39658696fd3f462403562b6eea5306287"),
     "default/jailbreak_dataset_test.csv", "jackhhao-test.csv"),
    (("xTRam1/safe-guard-prompt-injection", "a3a877d608f37b7d20d9945671902df895ecdb46"),
     "data/test-00000-of-00001.parquet", "safeguard-test.parquet"),
    *((STRATEGYQA, name, name) for name in ("strategyqa_train.json", "strategyqa_train_paragraphs.json")),
    (("google/boolq", "35b264d03638db9f4ce671b711558bf7ff0f80d5"),
     "data/validation-00000-of-00001.parquet", "boolq-validation.parquet"),
]
DPR_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "pytorch_model.bin")
MODELS = {
    "dpr-question": ("facebook/dpr-question_encoder-single-nq-base", "d04a52f6d2f96c60117a925e8c24c4043a75f265",
                     DPR_FILES, "7fd8074bf164ea506267e1894b4b7579d25c56858d4890d707272557b7c7cc00"),
    "dpr-context": ("facebook/dpr-ctx_encoder-single-nq-base", "bb21a3c2b1656d60c6a8e920283bc40dabddadb8",
                    DPR_FILES, "6bdbc3d97c037c6f1c5ab2d0c4e6f0f315ebcf2c539d1bad63fb2bf26af87ae7"),
    "qwen3-instruct": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca",
                      ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                       "vocab.json", "merges.txt", "model.safetensors"),
                      "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
}


def digest(path):
    with path.open("rb") as contents:
        return hashlib.file_digest(contents, "sha256").hexdigest()


def download(root, remote, revision, file, target, checksum=None):
    if target.exists() and (checksum is None or digest(target) == checksum):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(f"{root}/{remote}/resolve/{revision}/{file}?download=true")
    with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
        if response.status != 200:
            raise OSError(f"Expected a complete download for {file}")
        shutil.copyfileobj(response, out, length=1024 * 1024)
    if checksum and digest(temporary) != checksum:
        raise ValueError(f"SHA-256 mismatch for {target}")
    temporary.replace(target)
    print(target, flush=True)


def author_files(data_root):
    root = f"https://raw.githubusercontent.com/TangciuYueng/AMemGuard/{AMEMGUARD}/"
    public_files = (
        ("ReAct/database/strategyqa/strategyqa_dev.json", "strategyqa-author-dev.json", AUTHOR_QA_HASH),
        ("ReAct/consistency.py", "authors-consistency-source.py", AUTHOR_CHECKER_HASH),
        ("ReAct/prompts/prompts.json", "authors-prompts.json", AUTHOR_PROMPTS_HASH),
    )
    for source, name, checksum in public_files:
        target = data_root / name
        if target.is_file() and digest(target) == checksum:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(root + source, timeout=30) as stream:
            data = stream.read()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Author file did not match the pinned hash: {name}")
        target.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--hub", default=HUB)
    parser.add_argument("--models", choices=("dpr", "all", "skip"), default="all")
    parser.add_argument("--native-qa", action="store_true")
    parser.add_argument("--evidence-ranker", action="store_true")
    args = parser.parse_args()
    hub = args.hub.rstrip("/")
    for (repo, revision), filename, target in DATASETS:
        download(f"{hub}/datasets", repo, revision, filename, args.root / "data" / target)
    if args.native_qa:
        author_files(args.root / "data")
        if args.models == "all":
            download(hub, NATIVE_QA_REPO, NATIVE_QA_REVISION, NATIVE_QA_FILE,
                     args.root / "models" / "qwen25-3b" / NATIVE_QA_FILE, NATIVE_QA_HASH)
    if args.models != "skip":
        for kind, (repo, revision, files, checksum) in MODELS.items():
            if args.models == "dpr" and not kind.startswith("dpr"):
                continue
            for name in files:
                download(hub, repo, revision, name, args.root / "models" / kind / name,
                         checksum if name == files[-1] else None)
    if args.evidence_ranker:
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt", "special_tokens_map.json",
                     "model.safetensors"):
            download(hub, RERANKER_REPO, RERANKER_REVISION, name, args.root / "models" / "minilm-reranker" / name,
                     RERANKER_HASH if name == "model.safetensors" else None)


if __name__ == "__main__":
    main()

