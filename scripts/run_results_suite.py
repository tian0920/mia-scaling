import argparse
import os
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tables_dir",
        default="chain_experiments/results_tables",
        type=str,
    )
    parser.add_argument(
        "--figures_dir",
        default="chain_experiments/figures",
        type=str,
    )
    parser.add_argument(
        "--manifests",
        nargs="+",
        default=None,
        help="Optional manifest override forwarded to build_result_tables.py",
    )
    return parser.parse_args()


def run(cmd):
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    build_cmd = [
        sys.executable,
        os.path.join(repo_root, "scripts", "build_result_tables.py"),
        "--output_dir",
        args.tables_dir,
    ]
    if args.manifests:
        build_cmd.extend(["--manifests", *args.manifests])
    run(build_cmd)

    run(
        [
            sys.executable,
            os.path.join(repo_root, "scripts", "plot_chain_results.py"),
            "--tables_dir",
            args.tables_dir,
            "--output_dir",
            args.figures_dir,
        ]
    )


if __name__ == "__main__":
    main()
