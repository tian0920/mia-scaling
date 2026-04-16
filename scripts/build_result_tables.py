import argparse
import os
from typing import Dict, List, Optional

from chain_experiment_utils import ensure_dir, load_manifest


DEFAULT_MANIFESTS = [
    "chain_experiments/manifests/chain_pythia28b_ws_main_v1.json",
    "chain_experiments/manifests/chain_pythia28b_ws_budget_small_v1.json",
    "chain_experiments/manifests/chain_pythia28b_ws_budget_medium_v1.json",
    "chain_experiments/manifests/chain_pythia28b_ws_budget_large_v1.json",
    "chain_experiments/manifests/chain_pythia28b_lora_medium_v1.json",
    "chain_experiments/manifests/chain_pythia28b_distill_medium_v1.json",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", nargs="+", default=DEFAULT_MANIFESTS)
    parser.add_argument(
        "--output_dir",
        default="chain_experiments/results_tables",
        type=str,
    )
    return parser.parse_args()


def get_transfer_report_path(manifest: Dict) -> str:
    root_dir = manifest.get("output", {}).get("root_dir", "chain_experiments")
    exp_id = manifest["experiment"]["id"]
    return os.path.join(
        root_dir,
        "aggregation",
        exp_id,
        "summary",
        "transfer_report.csv",
    )


def get_node_budget(manifest: Dict, node_id: str) -> Optional[int]:
    all_nodes = list(manifest.get("chain", {}).get("nodes", [])) + list(
        manifest.get("baselines", [])
    )
    for node in all_nodes:
        if node["node_id"] == node_id:
            train_data = node.get("train_data", {})
            if "max_train_tokens" in train_data:
                return int(train_data["max_train_tokens"])
            if "match_train_tokens_to" in train_data:
                return None
    return None


def get_mechanism(manifest: Dict) -> str:
    nodes = manifest.get("chain", {}).get("nodes", [])
    for node in nodes:
        auth_in = node.get("authorization_in")
        if auth_in:
            return auth_in["mechanism"]
    return "none"


def infer_budget_label(exp_id: str) -> str:
    if "budget_small" in exp_id:
        return "small"
    if "budget_medium" in exp_id or "ws_main" in exp_id:
        return "medium"
    if "budget_large" in exp_id:
        return "large"
    return "medium"


def select_best_chunk(df):
    rows = []
    for target_model_id, node_df in df.groupby("target_model_id"):
        node_df = node_df.dropna(subset=["document_auc"], how="all")
        if node_df.empty:
            rows.append(df[df["target_model_id"] == target_model_id].iloc[0].to_dict())
            continue
        best_row = node_df.sort_values(
            by=["document_auc", "collection_auc", "chunk_auc"],
            ascending=False,
            na_position="last",
        ).iloc[0]
        rows.append(best_row.to_dict())
    return pd.DataFrame(rows)


def build_experiment_rows(manifest_path: str) -> List[Dict]:
    import pandas as pd

    manifest = load_manifest(manifest_path)
    exp_id = manifest["experiment"]["id"]
    mechanism = get_mechanism(manifest)
    report_path = get_transfer_report_path(manifest)
    if not os.path.exists(report_path):
        return []

    df = pd.read_csv(report_path)
    if df.empty:
        return []
    best_df = select_best_chunk(df)

    rows = []
    for _, row in best_df.iterrows():
        target_model_id = row["target_model_id"]
        rows.append(
            {
                "experiment_id": exp_id,
                "manifest_path": manifest_path,
                "mechanism": mechanism,
                "budget_label": infer_budget_label(exp_id),
                "target_model_id": target_model_id,
                "role": row.get("role"),
                "parent_id": row.get("parent_id"),
                "best_chunk_size": row.get("chunk_size"),
                "document_auc": row.get("document_auc"),
                "collection_auc": row.get("collection_auc"),
                "chunk_auc": row.get("chunk_auc"),
                "transfer_ratio_vs_A": row.get("transfer_ratio_vs_A"),
                "node_train_tokens": get_node_budget(manifest, target_model_id),
            }
        )
    return rows


def build_main_comparison_table(all_rows):
    keep_experiments = [
        "chain_pythia28b_ws_main_v1",
        "chain_pythia28b_lora_medium_v1",
        "chain_pythia28b_distill_medium_v1",
    ]
    table = all_rows[all_rows["experiment_id"].isin(keep_experiments)].copy()
    return table.sort_values(["experiment_id", "target_model_id"])


def build_budget_scan_table(all_rows):
    keep_experiments = [
        "chain_pythia28b_ws_budget_small_v1",
        "chain_pythia28b_ws_budget_medium_v1",
        "chain_pythia28b_ws_budget_large_v1",
    ]
    table = all_rows[all_rows["experiment_id"].isin(keep_experiments)].copy()
    return table.sort_values(["experiment_id", "target_model_id"])


def build_paper_table_template(main_table):
    pivot = main_table.pivot_table(
        index=["experiment_id", "mechanism"],
        columns="target_model_id",
        values="document_auc",
        aggfunc="first",
    ).reset_index()
    ordered_columns = [
        "experiment_id",
        "mechanism",
        "M_A",
        "M_B",
        "M_B_noA",
        "M_C",
        "M_C_noA",
    ]
    for col in ordered_columns:
        if col not in pivot.columns:
            pivot[col] = None
    return pivot[ordered_columns]


def main():
    args = parse_args()
    import pandas as pd

    ensure_dir(args.output_dir)

    rows: List[Dict] = []
    for manifest_path in args.manifests:
        rows.extend(build_experiment_rows(manifest_path))

    if not rows:
        raise FileNotFoundError(
            "No transfer_report.csv files were found for the provided manifests."
        )

    all_rows = pd.DataFrame(rows)
    all_rows.to_csv(os.path.join(args.output_dir, "all_experiments_long.csv"), index=False)

    main_table = build_main_comparison_table(all_rows)
    main_table.to_csv(os.path.join(args.output_dir, "main_comparison_long.csv"), index=False)

    budget_table = build_budget_scan_table(all_rows)
    budget_table.to_csv(os.path.join(args.output_dir, "budget_scan_long.csv"), index=False)

    paper_table = build_paper_table_template(main_table)
    paper_table.to_csv(os.path.join(args.output_dir, "paper_table_template.csv"), index=False)


if __name__ == "__main__":
    main()
