import argparse
import os
from typing import Dict, List, Optional

import pandas as pd

from chain_experiment_utils import (
    get_experiment_id,
    get_nodes,
    load_manifest,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--aggregation_root", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    parser.add_argument("--output_json", default=None, type=str)
    return parser.parse_args()


def load_document_auc(path: str) -> Dict[str, Optional[float]]:
    if not os.path.exists(path):
        return {"document_auc": None, "chunk_auc": None}
    df = pd.read_csv(path)
    if df.empty:
        return {"document_auc": None, "chunk_auc": None}
    best_row = df.loc[df["auc_roc"].idxmax()]
    return {
        "document_auc": float(best_row["auc_roc"]),
        "chunk_auc": float(best_row["roc_auc_chunk"]),
    }


def load_collection_auc(path: str) -> Dict[str, Optional[float]]:
    if not os.path.exists(path):
        return {"collection_auc": None}
    df = pd.read_csv(path)
    if df.empty:
        return {"collection_auc": None}
    best_row = df.loc[df["auc"].idxmax()]
    return {"collection_auc": float(best_row["auc"])}


def build_rows(manifest: Dict, aggregation_root: str) -> List[Dict]:
    rows: List[Dict] = []
    scoring = manifest.get("scoring", {})
    chunk_sizes = scoring.get("chunk_sizes", [2048])
    modes = set(scoring.get("modes", ["document", "collection"]))
    exp_id = get_experiment_id(manifest)

    doc_baseline_auc = None
    for node in get_nodes(manifest):
        node_id = node["node_id"]
        mechanism = "none"
        auth_in = node.get("authorization_in")
        if auth_in:
            mechanism = auth_in["mechanism"]

        for chunk_size in chunk_sizes:
            row = {
                "experiment_id": exp_id,
                "target_model_id": node_id,
                "role": node.get("role"),
                "parent_id": node.get("parent_id"),
                "mechanism": mechanism,
                "privacy_target": manifest["privacy_target"]["target_id"],
                "chunk_size": chunk_size,
                "document_auc": None,
                "chunk_auc": None,
                "collection_auc": None,
            }

            if "document" in modes:
                doc_summary = os.path.join(
                    aggregation_root,
                    node_id,
                    "document",
                    str(chunk_size),
                    "summary.csv",
                )
                row.update(load_document_auc(doc_summary))

            if "collection" in modes:
                collection_summary = os.path.join(
                    aggregation_root,
                    node_id,
                    "collection",
                    str(chunk_size),
                    "summary.csv",
                )
                row.update(load_collection_auc(collection_summary))

            if node_id == "M_A" and row["document_auc"] is not None:
                doc_baseline_auc = row["document_auc"]
            rows.append(row)

    if doc_baseline_auc is not None:
        for row in rows:
            if row["document_auc"] is None:
                row["transfer_ratio_vs_A"] = None
            else:
                row["transfer_ratio_vs_A"] = row["document_auc"] / doc_baseline_auc
    else:
        for row in rows:
            row["transfer_ratio_vs_A"] = None

    return rows


def main():
    args = parse_args()
    manifest = load_manifest(args.config)
    rows = build_rows(manifest, args.aggregation_root)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
        df.to_json(args.output_json, orient="records", indent=2)


if __name__ == "__main__":
    main()
