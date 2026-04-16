import argparse
import json
import os
import random
import sys

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from precompute_document_mia_scores import create_chunks, inference
from scripts.device_utils import empty_cuda_cache, log_cuda_status
from scripts.model_utils import load_causal_lm_for_inference
from scripts.chain_experiment_utils import ensure_dir, read_jsonl, write_json


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", required=True, type=str)
    parser.add_argument("--members_path", required=True, type=str)
    parser.add_argument("--nonmembers_path", required=True, type=str)
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--max_length", default=2048, type=int)
    parser.add_argument("--min_chars", default=100, type=int)
    parser.add_argument("--cache_dir", default="/tmp", type=str)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--privacy_target", default="A_private", type=str)
    return parser.parse_args()


def score_documents(rows, tokenizer, model, max_length, min_chars, label):
    outputs = []
    normalized_rows = []
    for row in tqdm(rows):
        text = row["text"]
        chunks = create_chunks(text, tokenizer, max_length)
        doc_features = []
        for chunk in chunks:
            if len(chunk) > min_chars:
                doc_features.append({"pred": inference(model, tokenizer, chunk), "label": label})
        outputs.append(doc_features)
        normalized_rows.append({"text": text})
        empty_cuda_cache()
    return outputs, normalized_rows


def main():
    args = parse_args()
    random.seed(args.seed)
    ensure_dir(args.output_path)
    log_cuda_status("precompute_document_scores_explicit")

    model = load_causal_lm_for_inference(args.model_name_or_path, args.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, cache_dir=args.cache_dir)

    members = read_jsonl(args.members_path)
    nonmembers = read_jsonl(args.nonmembers_path)

    member_scores, member_docs = score_documents(
        members, tokenizer, model, args.max_length, args.min_chars, 1
    )
    nonmember_scores, nonmember_docs = score_documents(
        nonmembers, tokenizer, model, args.max_length, args.min_chars, 0
    )

    with open(os.path.join(args.output_path, "mia_members.jsonl"), "w", encoding="utf-8") as f:
        for row in member_scores:
            f.write(json.dumps(row) + "\n")

    with open(
        os.path.join(args.output_path, "mia_nonmembers.jsonl"), "w", encoding="utf-8"
    ) as f:
        for row in nonmember_scores:
            f.write(json.dumps(row) + "\n")

    write_json(
        os.path.join(args.output_path, "score_manifest.json"),
        {
            "target_model_path": args.model_name_or_path,
            "privacy_target": args.privacy_target,
            "members_path": args.members_path,
            "nonmembers_path": args.nonmembers_path,
            "mode": "document",
            "chunk_size": args.max_length,
            "min_chars": args.min_chars,
        },
    )

    try:
        from datasets import Dataset

        Dataset.from_list(member_docs).save_to_disk(os.path.join(args.output_path, "members"))
        Dataset.from_list(nonmember_docs).save_to_disk(
            os.path.join(args.output_path, "nonmembers")
        )
    except ImportError:
        pass


if __name__ == "__main__":
    main()
