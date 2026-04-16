import argparse
import os
import subprocess
import sys
from typing import List

from chain_experiment_utils import (
    collect_missing_manifest_inputs,
    ensure_dir,
    format_missing_manifest_inputs,
    get_experiment_id,
    get_node_model_path,
    get_nodes,
    get_output_root,
    load_manifest,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["prepare_train_data", "train", "document_scores", "document_agg", "collection_scores", "collection_agg", "summary"],
        choices=[
            "prepare_train_data",
            "train",
            "document_scores",
            "document_agg",
            "collection_scores",
            "collection_agg",
            "summary",
        ],
    )
    return parser.parse_args()


def run(cmd: List[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    manifest = load_manifest(args.config)
    missing_inputs = collect_missing_manifest_inputs(manifest, args.stages)
    if missing_inputs:
        raise FileNotFoundError(format_missing_manifest_inputs(missing_inputs))

    exp_id = get_experiment_id(manifest)
    root_dir = get_output_root(manifest)
    scoring = manifest.get("scoring", {})
    chunk_sizes = scoring.get("chunk_sizes", [2048])
    cache_dir = scoring.get("cache_dir", "/tmp")
    min_chars = scoring.get("min_chars", 100)
    seed = manifest["experiment"].get("seed", 0)
    members_path = manifest["privacy_target"]["members_path"]
    nonmembers_path = manifest["privacy_target"]["nonmembers_path"]
    modes = set(scoring.get("modes", ["document", "collection"]))

    scores_root = os.path.join(root_dir, "scores", exp_id)
    aggregation_root = os.path.join(root_dir, "aggregation", exp_id)
    ensure_dir(scores_root)
    ensure_dir(aggregation_root)

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    for node in get_nodes(manifest):
        node_id = node["node_id"]
        model_path = get_node_model_path(manifest, node_id)

        if "prepare_train_data" in args.stages:
            run(
                [
                    sys.executable,
                    os.path.join(repo_root, "scripts", "prepare_training_data.py"),
                    "--config",
                    args.config,
                    "--node_id",
                    node_id,
                    "--cache_dir",
                    cache_dir,
                ]
            )

        if "train" in args.stages:
            run(
                [
                    sys.executable,
                    os.path.join(repo_root, "scripts", "train_chain_node.py"),
                    "--config",
                    args.config,
                    "--node_id",
                    node_id,
                    "--output_dir",
                    os.path.dirname(model_path),
                ]
            )

        if "document_scores" in args.stages and "document" in modes:
            for chunk_size in chunk_sizes:
                out_dir = os.path.join(scores_root, node_id, "document", str(chunk_size))
                run(
                    [
                        sys.executable,
                        os.path.join(repo_root, "scripts", "precompute_document_scores_explicit.py"),
                        "--model_name_or_path",
                        model_path,
                        "--members_path",
                        members_path,
                        "--nonmembers_path",
                        nonmembers_path,
                        "--output_path",
                        out_dir,
                        "--max_length",
                        str(chunk_size),
                        "--min_chars",
                        str(min_chars),
                        "--cache_dir",
                        cache_dir,
                        "--seed",
                        str(seed),
                        "--privacy_target",
                        manifest["privacy_target"]["target_id"],
                    ]
                )

        if "document_agg" in args.stages and "document" in modes:
            doc_cfg = manifest.get("aggregation", {}).get("document", {})
            for chunk_size in chunk_sizes:
                run(
                    [
                        sys.executable,
                        os.path.join(repo_root, "scripts", "run_document_aggregation.py"),
                        "--mia_path",
                        os.path.join(scores_root, node_id, "document", str(chunk_size)),
                        "--output_dir",
                        os.path.join(aggregation_root, node_id, "document", str(chunk_size)),
                        "--training_set_size_per_class",
                        str(doc_cfg.get("training_set_size_per_class", 950)),
                        "--known_datasets",
                        str(doc_cfg.get("known_datasets", 50)),
                        "--batch_size",
                        str(doc_cfg.get("batch_size", 32)),
                        "--seed",
                        str(seed),
                    ]
                )

        if "collection_scores" in args.stages and "collection" in modes:
            for chunk_size in chunk_sizes:
                out_dir = os.path.join(scores_root, node_id, "collection", str(chunk_size))
                run(
                    [
                        sys.executable,
                        os.path.join(repo_root, "scripts", "precompute_collection_scores_explicit.py"),
                        "--model_name_or_path",
                        model_path,
                        "--members_path",
                        members_path,
                        "--nonmembers_path",
                        nonmembers_path,
                        "--output_path",
                        out_dir,
                        "--cache_dir",
                        cache_dir,
                        "--seed",
                        str(seed),
                        "--privacy_target",
                        manifest["privacy_target"]["target_id"],
                    ]
                )

        if "collection_agg" in args.stages and "collection" in modes:
            collection_cfg = manifest.get("aggregation", {}).get("collection", {})
            for chunk_size in chunk_sizes:
                run(
                    [
                        sys.executable,
                        os.path.join(repo_root, "scripts", "run_collection_aggregation.py"),
                        "--mia_path",
                        os.path.join(scores_root, node_id, "collection", str(chunk_size)),
                        "--output_dir",
                        os.path.join(aggregation_root, node_id, "collection", str(chunk_size)),
                        "--training_set_size_per_class",
                        str(collection_cfg.get("training_set_size_per_class", 1000)),
                        "--known_datasets",
                        str(collection_cfg.get("known_datasets", 500)),
                        "--eval_set_size_per_class",
                        str(collection_cfg.get("eval_set_size_per_class", 1000)),
                        "--num_docs_per_dataset",
                        str(collection_cfg.get("num_docs_per_dataset", 100)),
                        "--batch_size",
                        str(collection_cfg.get("batch_size", 128)),
                        "--seed",
                        str(seed),
                    ]
                )

    if "summary" in args.stages:
        summary_dir = os.path.join(aggregation_root, "summary")
        run(
            [
                sys.executable,
                os.path.join(repo_root, "scripts", "summarize_transfer.py"),
                "--config",
                args.config,
                "--aggregation_root",
                aggregation_root,
                "--output_csv",
                os.path.join(summary_dir, "transfer_report.csv"),
                "--output_json",
                os.path.join(summary_dir, "transfer_report.json"),
            ]
        )


if __name__ == "__main__":
    main()
