import argparse
import os

from chain_experiment_utils import ensure_dir


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tables_dir",
        default="chain_experiments/results_tables",
        type=str,
    )
    parser.add_argument(
        "--output_dir",
        default="chain_experiments/figures",
        type=str,
    )
    return parser.parse_args()


def plot_budget_scan(df, output_path: str) -> None:
    import matplotlib.pyplot as plt

    budget_order = {
        "small": 250000,
        "medium": 1000000,
        "large": 4000000,
    }
    plot_df = df[
        df["target_model_id"].isin(["M_B", "M_C", "M_B_noA", "M_C_noA"])
    ].copy()
    plot_df["x_tokens"] = plot_df["budget_label"].map(budget_order)

    plt.figure(figsize=(8, 5))
    for target_model_id, label in [
        ("M_B", "M_B"),
        ("M_C", "M_C"),
        ("M_B_noA", "M_B_noA"),
        ("M_C_noA", "M_C_noA"),
    ]:
        node_df = plot_df[plot_df["target_model_id"] == target_model_id].sort_values("x_tokens")
        if node_df.empty:
            continue
        plt.plot(
            node_df["x_tokens"],
            node_df["document_auc"],
            marker="o",
            label=label,
        )
    plt.xscale("log")
    plt.xlabel("Adaptation Token Budget")
    plt.ylabel("Document AUC on A_private")
    plt.title("Leakage Across Hop Budgets")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_mechanism_comparison(df, output_path: str) -> None:
    import matplotlib.pyplot as plt

    keep = df[df["experiment_id"].isin(
        [
            "chain_pythia28b_ws_main_v1",
            "chain_pythia28b_lora_medium_v1",
            "chain_pythia28b_distill_medium_v1",
        ]
    )].copy()
    mechanism_names = {
        "weight_share": "Weight Share",
        "lora_share": "LoRA Share",
        "distill_logits": "Distill",
    }
    model_order = ["M_B", "M_C", "M_B_noA", "M_C_noA"]
    mechanisms = []
    for mechanism in keep["mechanism"].dropna().unique():
        if mechanism not in mechanisms:
            mechanisms.append(mechanism)
    mechanisms = sorted(mechanisms)

    width = 0.2
    x_positions = list(range(len(model_order)))
    plt.figure(figsize=(9, 5))
    for idx, mechanism in enumerate(mechanisms):
        mech_df = keep[keep["mechanism"] == mechanism]
        values = []
        for model_id in model_order:
            row = mech_df[mech_df["target_model_id"] == model_id]
            values.append(None if row.empty else float(row.iloc[0]["document_auc"]))
        offsets = [x + (idx - (len(mechanisms) - 1) / 2) * width for x in x_positions]
        plt.bar(offsets, values, width=width, label=mechanism_names.get(mechanism, mechanism))
    plt.xticks(x_positions, model_order)
    plt.ylabel("Document AUC on A_private")
    plt.title("Mechanism Comparison at Medium Budget")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_transfer_ratio(df, output_path: str) -> None:
    import matplotlib.pyplot as plt

    keep = df[df["experiment_id"].isin(
        [
            "chain_pythia28b_ws_main_v1",
            "chain_pythia28b_lora_medium_v1",
            "chain_pythia28b_distill_medium_v1",
        ]
    )].copy()
    keep = keep[keep["target_model_id"].isin(["M_B", "M_C"])]
    mechanism_names = {
        "weight_share": "Weight Share",
        "lora_share": "LoRA Share",
        "distill_logits": "Distill",
    }
    plt.figure(figsize=(8, 5))
    for mechanism in sorted(keep["mechanism"].dropna().unique()):
        mech_df = keep[keep["mechanism"] == mechanism].copy()
        mech_df["hop"] = mech_df["target_model_id"].map({"M_B": 1, "M_C": 2})
        mech_df = mech_df.sort_values("hop")
        plt.plot(
            mech_df["hop"],
            mech_df["transfer_ratio_vs_A"],
            marker="o",
            label=mechanism_names.get(mechanism, mechanism),
        )
    plt.xticks([1, 2], ["B hop", "C hop"])
    plt.ylabel("Transfer Ratio vs M_A")
    plt.title("Hop-wise Leakage Retention")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    args = parse_args()
    import pandas as pd

    ensure_dir(args.output_dir)

    all_experiments = pd.read_csv(os.path.join(args.tables_dir, "all_experiments_long.csv"))
    budget_scan = pd.read_csv(os.path.join(args.tables_dir, "budget_scan_long.csv"))
    main_comparison = pd.read_csv(os.path.join(args.tables_dir, "main_comparison_long.csv"))

    plot_budget_scan(
        budget_scan,
        os.path.join(args.output_dir, "budget_scan_document_auc.png"),
    )
    plot_mechanism_comparison(
        main_comparison,
        os.path.join(args.output_dir, "mechanism_comparison_document_auc.png"),
    )
    plot_transfer_ratio(
        all_experiments,
        os.path.join(args.output_dir, "hop_transfer_ratio.png"),
    )


if __name__ == "__main__":
    main()
