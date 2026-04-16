import argparse
import os
import random
from typing import Dict, List, Optional, Tuple

from chain_experiment_utils import (
    dataset_source_to_string,
    ensure_dir,
    get_experiment_id,
    get_node_by_id,
    get_nodes,
    get_parent_model_path,
    get_prepared_train_dir,
    get_prepared_train_jsonl,
    get_prepared_train_metadata,
    load_rows_from_dataset_source,
    load_manifest,
    resolve_dataset_sources,
    write_json,
    write_jsonl,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--node_id", default=None, type=str)
    parser.add_argument("--cache_dir", default="/tmp", type=str)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_tokenizer(model_path: str, cache_dir: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=cache_dir)
    return tokenizer


def normalize_row(row: Dict, fallback_source: str) -> Dict:
    if "text" not in row:
        raise ValueError("Training rows must contain a 'text' field.")
    normalized = dict(row)
    normalized["source_dataset"] = normalized.get("source_dataset") or fallback_source
    normalized["meta"] = normalized.get("meta", {})
    normalized["meta"].setdefault("length_chars", len(normalized["text"]))
    return normalized


def attach_token_counts(rows: List[Dict], tokenizer) -> List[Dict]:
    enriched: List[Dict] = []
    for row in rows:
        token_count = len(tokenizer.encode(row["text"], add_special_tokens=False))
        enriched_row = dict(row)
        enriched_row["meta"] = dict(enriched_row.get("meta", {}))
        enriched_row["meta"]["length_tokens"] = token_count
        enriched.append(enriched_row)
    return enriched


def truncate_rows_by_budget(
    rows: List[Dict],
    max_train_tokens: Optional[int],
) -> Tuple[List[Dict], int]:
    if max_train_tokens is None:
        total_tokens = sum(row["meta"]["length_tokens"] for row in rows)
        return rows, total_tokens

    selected: List[Dict] = []
    running_tokens = 0
    for row in rows:
        row_tokens = row["meta"]["length_tokens"]
        if selected and running_tokens + row_tokens > max_train_tokens:
            break
        if not selected and row_tokens > max_train_tokens:
            selected.append(row)
            running_tokens += row_tokens
            break
        selected.append(row)
        running_tokens += row_tokens
    return selected, running_tokens


def get_target_token_budget(manifest: Dict, node: Dict, exp_seed: int) -> Optional[int]:
    train_data = node.get("train_data", {})
    if "max_train_tokens" in train_data:
        return int(train_data["max_train_tokens"])

    match_node_id = train_data.get("match_train_tokens_to") or node.get("matched_to")
    if not match_node_id:
        return None

    metadata_path = get_prepared_train_metadata(manifest, match_node_id)
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"Cannot match token budget to {match_node_id}; "
            f"missing prepared metadata at {metadata_path}."
        )
    import json

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return int(metadata["selected_train_tokens"])


def prepare_node(manifest: Dict, node_id: str, cache_dir: str, overwrite: bool) -> None:
    node = get_node_by_id(manifest, node_id)
    train_data = node.get("train_data", {})
    include_ids = train_data.get("include", [])
    if not include_ids:
        raise ValueError(f"Node {node_id} does not define train_data.include.")

    out_dir = get_prepared_train_dir(manifest, node_id)
    out_jsonl = get_prepared_train_jsonl(manifest, node_id)
    out_meta = get_prepared_train_metadata(manifest, node_id)
    if os.path.exists(out_jsonl) and not overwrite:
        raise FileExistsError(
            f"Prepared dataset already exists for {node_id}: {out_jsonl}. "
            "Pass --overwrite to replace it."
        )
    ensure_dir(out_dir)

    dataset_sources = resolve_dataset_sources(manifest, include_ids)
    tokenizer = load_tokenizer(get_parent_model_path(manifest, node_id), cache_dir)
    all_rows: List[Dict] = []
    for dataset_id, dataset_source in zip(include_ids, dataset_sources):
        rows = [
            normalize_row(row, dataset_id)
            for row in load_rows_from_dataset_source(dataset_source)
        ]
        all_rows.extend(rows)

    enriched_rows = attach_token_counts(all_rows, tokenizer)
    seed = manifest["experiment"].get("seed", 0)
    sampling_strategy = train_data.get("sampling_strategy", "shuffle")
    if sampling_strategy == "shuffle":
        rng = random.Random(seed)
        rng.shuffle(enriched_rows)
    elif sampling_strategy == "sequential":
        pass
    elif sampling_strategy == "longest_first":
        enriched_rows = sorted(
            enriched_rows,
            key=lambda row: row["meta"]["length_tokens"],
            reverse=True,
        )
    else:
        raise ValueError(
            f"Unsupported sampling_strategy for {node_id}: {sampling_strategy}"
        )

    token_budget = get_target_token_budget(manifest, node, seed)
    selected_rows, selected_tokens = truncate_rows_by_budget(enriched_rows, token_budget)
    write_jsonl(out_jsonl, selected_rows)

    source_counts: Dict[str, int] = {}
    source_tokens: Dict[str, int] = {}
    for row in selected_rows:
        dataset_id = row["source_dataset"]
        source_counts[dataset_id] = source_counts.get(dataset_id, 0) + 1
        source_tokens[dataset_id] = source_tokens.get(dataset_id, 0) + row["meta"]["length_tokens"]

    write_json(
        out_meta,
        {
            "experiment_id": get_experiment_id(manifest),
            "node_id": node_id,
            "parent_model_path": get_parent_model_path(manifest, node_id),
            "included_datasets": include_ids,
            "resolved_sources": [
                dataset_source_to_string(dataset_source)
                for dataset_source in dataset_sources
            ],
            "sampling_strategy": sampling_strategy,
            "requested_token_budget": token_budget,
            "selected_rows": len(selected_rows),
            "selected_train_tokens": selected_tokens,
            "source_counts": source_counts,
            "source_tokens": source_tokens,
        },
    )


def main():
    args = parse_args()
    manifest = load_manifest(args.config)
    if args.node_id:
        prepare_node(manifest, args.node_id, args.cache_dir, args.overwrite)
        return

    primary_nodes = list(manifest.get("chain", {}).get("nodes", []))
    baseline_nodes = list(manifest.get("baselines", []))
    for node in primary_nodes + baseline_nodes:
        prepare_node(manifest, node["node_id"], args.cache_dir, args.overwrite)


if __name__ == "__main__":
    main()
