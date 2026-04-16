import argparse
import os
from typing import Dict, Iterable, List, Optional

from chain_experiment_utils import (
    ensure_dir,
    load_manifest,
    normalize_text_record,
    write_json,
    write_jsonl,
)


DEFAULT_DATASET_MAP = {
    "A_private": {
        "dataset_name": "parameterlab/scaling_mia_the_pile_00_arxiv",
        "split": "validation",
        "owner": "A",
        "default_source_dataset": "A_private",
        "output_kind": "members",
    },
    "B_delta": {
        "dataset_name": "parameterlab/scaling_mia_the_pile_00_wiki",
        "split": "validation",
        "owner": "B",
        "default_source_dataset": "B_delta",
        "output_kind": "train",
    },
    "C_delta": {
        "dataset_name": "parameterlab/scaling_mia_the_pile_00_Github",
        "split": "validation",
        "owner": "C",
        "default_source_dataset": "C_delta",
        "output_kind": "train",
    },
}

DEFAULT_ATTACK_NONMEMBERS = {
    "dataset_name": "parameterlab/scaling_mia_the_pile_00_arxiv",
    "split": "test",
    "owner": "external",
    "default_source_dataset": "A_nonmembers_matched",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--cache_dir", default="/tmp", type=str)
    parser.add_argument(
        "--max_docs_per_dataset",
        default=None,
        type=int,
        help="Optional cap applied independently to A_private, B_delta, and C_delta.",
    )
    parser.add_argument(
        "--max_attack_nonmembers",
        default=None,
        type=int,
        help="Optional cap applied to the A non-member attack set.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def _resolve_manifest_output_path(manifest: Dict, dataset_id: str) -> str:
    dataset_cfg = manifest.get("datasets", {}).get(dataset_id)
    if not dataset_cfg:
        raise KeyError(f"Dataset {dataset_id} is not defined in the manifest.")
    path = dataset_cfg.get("path")
    if not path:
        raise ValueError(
            f"Dataset {dataset_id} does not define a local output path in the manifest."
        )
    return path


def _load_hf_rows(
    dataset_name: str,
    split: str,
    cache_dir: str,
    text_field: str = "text",
    max_docs: Optional[int] = None,
) -> Iterable[Dict]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split, cache_dir=cache_dir)
    if text_field not in ds.column_names:
        raise ValueError(
            f"Dataset {dataset_name}[{split}] does not contain the text field '{text_field}'."
        )

    count = 0
    for row in ds:
        yield row
        count += 1
        if max_docs is not None and count >= max_docs:
            break


def _normalize_rows(
    rows: Iterable[Dict],
    default_split: str,
    owner: str,
    default_source_dataset: str,
) -> List[Dict]:
    normalized_rows: List[Dict] = []
    for row in rows:
        normalized = normalize_text_record(row, default_split, owner)
        normalized["source_dataset"] = normalized["source_dataset"] or default_source_dataset
        normalized_rows.append(normalized)
    return normalized_rows


def _write_rows(path: str, rows: List[Dict], overwrite: bool) -> None:
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Pass --overwrite to replace it.")
    ensure_dir(os.path.dirname(path))
    write_jsonl(path, rows)


def main():
    args = parse_args()
    manifest = load_manifest(args.config)
    experiment_id = manifest["experiment"]["id"]

    generated_outputs = []
    dataset_summaries = {}

    for dataset_id, spec in DEFAULT_DATASET_MAP.items():
        output_path = _resolve_manifest_output_path(manifest, dataset_id)
        raw_rows = _load_hf_rows(
            dataset_name=spec["dataset_name"],
            split=spec["split"],
            cache_dir=args.cache_dir,
            max_docs=args.max_docs_per_dataset,
        )
        normalized_rows = _normalize_rows(
            raw_rows,
            default_split=spec["output_kind"],
            owner=spec["owner"],
            default_source_dataset=spec["default_source_dataset"],
        )
        _write_rows(output_path, normalized_rows, args.overwrite)
        generated_outputs.append(output_path)
        dataset_summaries[dataset_id] = {
            "dataset_name": spec["dataset_name"],
            "split": spec["split"],
            "num_rows": len(normalized_rows),
            "output_path": output_path,
        }

    members_path = manifest["privacy_target"]["members_path"]
    nonmembers_path = manifest["privacy_target"]["nonmembers_path"]

    a_private_rows = _load_hf_rows(
        dataset_name=DEFAULT_DATASET_MAP["A_private"]["dataset_name"],
        split=DEFAULT_DATASET_MAP["A_private"]["split"],
        cache_dir=args.cache_dir,
        max_docs=args.max_docs_per_dataset,
    )
    members_rows = _normalize_rows(
        a_private_rows,
        default_split="attack_member",
        owner="A",
        default_source_dataset="A_private",
    )
    _write_rows(members_path, members_rows, args.overwrite)
    generated_outputs.append(members_path)

    nonmember_raw_rows = _load_hf_rows(
        dataset_name=DEFAULT_ATTACK_NONMEMBERS["dataset_name"],
        split=DEFAULT_ATTACK_NONMEMBERS["split"],
        cache_dir=args.cache_dir,
        max_docs=args.max_attack_nonmembers,
    )
    nonmember_rows = _normalize_rows(
        nonmember_raw_rows,
        default_split="attack_nonmember",
        owner=DEFAULT_ATTACK_NONMEMBERS["owner"],
        default_source_dataset=DEFAULT_ATTACK_NONMEMBERS["default_source_dataset"],
    )
    _write_rows(nonmembers_path, nonmember_rows, args.overwrite)
    generated_outputs.append(nonmembers_path)

    write_json(
        os.path.join(
            os.path.dirname(nonmembers_path),
            "generation_manifest.json",
        ),
        {
            "experiment_id": experiment_id,
            "scheme": "A_private=arxiv/validation, B_delta=wiki/validation, C_delta=github/validation, A_nonmembers=arxiv/test",
            "max_docs_per_dataset": args.max_docs_per_dataset,
            "max_attack_nonmembers": args.max_attack_nonmembers,
            "generated_outputs": generated_outputs,
            "datasets": dataset_summaries,
            "attack_sets": {
                "members_path": members_path,
                "nonmembers_path": nonmembers_path,
                "members_dataset_name": DEFAULT_DATASET_MAP["A_private"]["dataset_name"],
                "members_split": DEFAULT_DATASET_MAP["A_private"]["split"],
                "num_members": len(members_rows),
                "nonmembers_dataset_name": DEFAULT_ATTACK_NONMEMBERS["dataset_name"],
                "nonmembers_split": DEFAULT_ATTACK_NONMEMBERS["split"],
                "num_nonmembers": len(nonmember_rows),
            },
        },
    )

    print(f"Generated chain corpora for experiment: {experiment_id}")
    for path in generated_outputs:
        print(path)


if __name__ == "__main__":
    main()
