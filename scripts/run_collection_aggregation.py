import argparse
import os
import random
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from collection_mia import run_dataset_inference_pvalues
from scripts.device_utils import get_torch_device, log_cuda_status, seed_cuda
from scripts.chain_experiment_utils import ensure_dir


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mia_path", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--training_set_size_per_class", default=1000, type=int)
    parser.add_argument("--known_datasets", default=500, type=int)
    parser.add_argument("--eval_set_size_per_class", default=1000, type=int)
    parser.add_argument("--num_docs_per_dataset", default=100, type=int)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--seed", default=None, type=int)
    parser.add_argument("--device", default=None, type=str)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    seed_cuda(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    seed = args.seed if args.seed is not None else random.randint(0, 100000)
    set_seed(seed)
    device = get_torch_device() if args.device is None else args.device
    log_cuda_status("run_collection_aggregation")
    ns = SimpleNamespace(
        mia_path=args.mia_path,
        training_set_size_per_class=args.training_set_size_per_class,
        known_datasets=args.known_datasets,
        eval_set_size_per_class=args.eval_set_size_per_class,
        batch_size=args.batch_size,
        device=device,
    )
    best_f1, best_pvalue, tpr, fpr, auc_roc, chunk_level_auc = run_dataset_inference_pvalues(
        ns,
        args.num_docs_per_dataset,
        args.known_datasets,
    )
    df = pd.DataFrame(
        [
            {
                "dataset_size": args.num_docs_per_dataset,
                "known_datasets": args.known_datasets,
                "training_size": args.training_set_size_per_class * 2,
                "eval_size": args.eval_set_size_per_class * 2,
                "f1": best_f1,
                "threshold": best_pvalue,
                "tpr": tpr,
                "fpr": fpr,
                "auc": auc_roc,
                "chunk_level_auc": chunk_level_auc,
                "seed": seed,
            }
        ]
    )
    df.to_csv(os.path.join(args.output_dir, "summary.csv"), index=False)


if __name__ == "__main__":
    main()
