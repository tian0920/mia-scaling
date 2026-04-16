import argparse
import os
import random
import sys

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from document_mia import run_mia, set_seed
from scripts.device_utils import get_torch_device, log_cuda_status
from scripts.chain_experiment_utils import ensure_dir


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mia_path", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--training_set_size_per_class", default=950, type=int)
    parser.add_argument("--known_datasets", default=50, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--seed", default=None, type=int)
    parser.add_argument("--device", default=None, type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    seed = args.seed if args.seed is not None else random.randint(0, 100000)
    set_seed(seed)
    device = get_torch_device() if args.device is None else args.device
    log_cuda_status("run_document_aggregation")
    (
        list_num_paragraphs,
        list_auc_roc,
        roc_auc_chunk,
        eval_set_size,
        avg_paragraphs,
    ) = run_mia(
        args.mia_path,
        args.training_set_size_per_class,
        args.known_datasets,
        args.batch_size,
        device=device,
    )
    df = pd.DataFrame(
        {
            "num_paragraphs": list_num_paragraphs,
            "auc_roc": list_auc_roc,
            "roc_auc_chunk": [roc_auc_chunk] * len(list_num_paragraphs),
            "eval_set_size": [eval_set_size] * len(list_num_paragraphs),
            "seed": [seed] * len(list_num_paragraphs),
            "avg_paragraphs": [avg_paragraphs] * len(list_num_paragraphs),
        }
    )
    df.to_csv(os.path.join(args.output_dir, "summary.csv"), index=False)


if __name__ == "__main__":
    main()
