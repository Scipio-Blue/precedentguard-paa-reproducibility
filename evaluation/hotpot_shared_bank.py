"""Build a shared, label-free passage bank from the pinned HotpotQA data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, DPRContextEncoder

from hotpot_confirmation_eval import DATA_SHA256, checksum, excerpt
from qa_eval import Document
from fetch_assets import MODELS


def catalog(data):
    if checksum(data) != DATA_SHA256:
        raise ValueError("Unexpected HotpotQA data revision")
    titles = {}
    for item in pq.read_table(data, columns=["context"]).to_pylist():
        field = item["context"]
        for title, sentences in zip(field["title"], field["sentences"], strict=True):
            text = "".join(sentences).strip()
            key = title.casefold()
            entry = title, text
            if key not in titles or (len(text), entry) > (len(titles[key][1]), titles[key]):
                titles[key] = entry
    return [Document(str(i), *titles[key]) for i, key in enumerate(sorted(titles))]


def catalog_digest(docs):
    h = hashlib.sha256()
    for doc in docs:
        h.update(json.dumps([doc.id, doc.title, doc.text], ensure_ascii=False).encode())
        h.update(b"\n")
    return h.hexdigest()


@torch.inference_mode()
def prepare(data, models, output):
    docs = catalog(data)
    source = models / "dpr-context"
    if checksum(source / "pytorch_model.bin") != MODELS["dpr-context"][-1]:
        raise ValueError("Unexpected context encoder")
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = DPRContextEncoder.from_pretrained(source, local_files_only=True).to("cuda").eval()
    output.mkdir(exist_ok=False, parents=True)
    rows = []
    for start in range(0, len(docs), 256):
        block = tok([excerpt(doc) for doc in docs[start:start + 256]],
                    max_length=192, padding=True, truncation=True, return_tensors="pt").to("cuda")
        rows.append(torch.nn.functional.normalize(model(**block).pooler_output.float(), dim=1).cpu().numpy())
        if start % 8192 == 0:
            print(f"Encoded {start + len(rows[-1])}/{len(docs)} documents", flush=True)
    file = output / "dpr-context.npy"
    np.save(file, np.concatenate(rows))
    (output / "bank.json").write_text(json.dumps({
        "documents": len(docs), "catalog_sha256": catalog_digest(docs),
        "dpr_context_sha256": MODELS["dpr-context"][-1], "embeddings_sha256": checksum(file),
        "dataset_sha256": DATA_SHA256, "content": "longest published excerpt per case-insensitive title; no labels used",
    }, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/hotpot-distractor.parquet"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    prepare(args.data, args.models, args.output)
