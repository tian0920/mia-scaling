import argparse
import os
import subprocess
import sys
from datetime import datetime
from typing import List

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
    parser.add_argument(
        "--manifests",
        nargs="+",
        default=DEFAULT_MANIFESTS,
        help="Manifest paths to run in sequence.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=None,
        choices=[
            "prepare_train_data",
            "train",
            "document_scores",
            "document_agg",
            "collection_scores",
            "collection_agg",
            "summary",
        ],
        help="Forwarded to run_chain_experiment.py. Defaults to that script's default.",
    )
    parser.add_argument(
        "--continue_on_error",
        action="store_true",
        help="Continue running later manifests if one manifest fails.",
    )
    parser.add_argument(
        "--log_root",
        default="chain_experiments/logs/batch_runs",
        type=str,
        help="Directory for per-manifest logs and batch summary.",
    )
    return parser.parse_args()


def run_one(
    manifest_path: str,
    repo_root: str,
    stages: List[str],
    log_root: str,
) -> int:
    manifest = load_manifest(manifest_path)
    exp_id = manifest["experiment"]["id"]
    ensure_dir(log_root)
    stdout_path = os.path.join(log_root, f"{exp_id}.stdout.log")
    stderr_path = os.path.join(log_root, f"{exp_id}.stderr.log")

    cmd = [
        sys.executable,
        os.path.join(repo_root, "scripts", "run_chain_experiment.py"),
        "--config",
        manifest_path,
    ]
    if stages:
        cmd.extend(["--stages", *stages])

    print("Running:", " ".join(cmd))
    with open(stdout_path, "w", encoding="utf-8") as stdout_f, open(
        stderr_path, "w", encoding="utf-8"
    ) as stderr_f:
        proc = subprocess.run(cmd, stdout=stdout_f, stderr=stderr_f)
    return proc.returncode


def main():
    args = parse_args()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_log_dir = os.path.join(args.log_root, timestamp)
    ensure_dir(batch_log_dir)

    rows = []
    for manifest_path in args.manifests:
        returncode = run_one(
            manifest_path=manifest_path,
            repo_root=repo_root,
            stages=args.stages,
            log_root=batch_log_dir,
        )
        exp_id = load_manifest(manifest_path)["experiment"]["id"]
        rows.append(
            {
                "manifest": manifest_path,
                "experiment_id": exp_id,
                "returncode": returncode,
            }
        )
        if returncode != 0 and not args.continue_on_error:
            break

    summary_path = os.path.join(batch_log_dir, "batch_summary.tsv")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("manifest\texperiment_id\treturncode\n")
        for row in rows:
            f.write(
                f"{row['manifest']}\t{row['experiment_id']}\t{row['returncode']}\n"
            )

    failed = [row for row in rows if row["returncode"] != 0]
    if failed:
        print(f"Batch finished with {len(failed)} failed run(s). Summary: {summary_path}")
        sys.exit(1)
    print(f"Batch finished successfully. Summary: {summary_path}")


if __name__ == "__main__":
    main()
