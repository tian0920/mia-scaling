import argparse
import os

from chain_experiment_utils import (
    ensure_dir,
    normalize_text_record,
    read_jsonl,
    write_json,
    write_jsonl,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_id", required=True, type=str)
    parser.add_argument("--members_path", required=True, type=str)
    parser.add_argument("--nonmembers_path", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--member_source", default="A_private", type=str)
    parser.add_argument(
        "--nonmember_source",
        default="A_nonmembers_matched",
        type=str,
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)

    members = [
        normalize_text_record(row, "attack_member", "A")
        for row in read_jsonl(args.members_path)
    ]
    for row in members:
        row["source_dataset"] = row["source_dataset"] or args.member_source

    nonmembers = [
        normalize_text_record(row, "attack_nonmember", "external")
        for row in read_jsonl(args.nonmembers_path)
    ]
    for row in nonmembers:
        row["source_dataset"] = row["source_dataset"] or args.nonmember_source

    members_out = os.path.join(args.output_dir, "A_members.jsonl")
    nonmembers_out = os.path.join(args.output_dir, "A_nonmembers.jsonl")
    write_jsonl(members_out, members)
    write_jsonl(nonmembers_out, nonmembers)

    write_json(
        os.path.join(args.output_dir, "attack_manifest.json"),
        {
            "experiment_id": args.experiment_id,
            "members_path": members_out,
            "nonmembers_path": nonmembers_out,
            "num_members": len(members),
            "num_nonmembers": len(nonmembers),
            "member_source": args.member_source,
            "nonmember_source": args.nonmember_source,
        },
    )


if __name__ == "__main__":
    main()
