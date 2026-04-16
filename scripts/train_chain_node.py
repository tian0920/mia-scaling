import argparse
import os
from typing import List

from chain_experiment_utils import (
    dataset_source_to_string,
    ensure_dir,
    get_node_by_id,
    get_node_model_path,
    get_parent_model_path,
    get_prepared_train_jsonl,
    load_manifest,
    resolve_dataset_sources,
    write_json,
)
from device_utils import log_cuda_status
from model_utils import apply_lora_if_requested, load_causal_lm_for_training


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--node_id", required=True, type=str)
    parser.add_argument("--output_dir", default=None, type=str)
    parser.add_argument("--cache_dir", default="/tmp", type=str)
    parser.add_argument("--overwrite_output_dir", action="store_true")
    return parser.parse_args()


def load_text_datasets(dataset_sources: List[dict]):
    from datasets import concatenate_datasets, load_dataset

    datasets = []
    for dataset_source in dataset_sources:
        if dataset_source["source"] == "jsonl":
            ds = load_dataset("json", data_files=dataset_source["path"], split="train")
        elif dataset_source["source"] == "huggingface":
            if dataset_source.get("streaming", False):
                raise ValueError(
                    "Streaming Hugging Face datasets are not supported during train stage. "
                    "Run prepare_train_data first or disable streaming."
                )
            load_kwargs = {
                "path": dataset_source["dataset_name"],
                "split": dataset_source.get("split", "train"),
            }
            config_name = dataset_source.get("dataset_config_name")
            if config_name:
                load_kwargs["name"] = config_name
            ds = load_dataset(**load_kwargs)
            text_field = dataset_source.get("text_field", "text")
            if text_field not in ds.column_names:
                raise ValueError(
                    f"Dataset {dataset_source_to_string(dataset_source)} must contain "
                    f"the text field '{text_field}'."
                )
            if text_field != "text":
                ds = ds.rename_column(text_field, "text")
        else:
            raise ValueError(
                f"Unsupported dataset source: {dataset_source.get('source')}"
            )

        if "text" not in ds.column_names:
            raise ValueError(
                f"Dataset {dataset_source_to_string(dataset_source)} must contain a 'text' column."
            )
        datasets.append(ds)
    if not datasets:
        raise ValueError("No training datasets were resolved for this node.")
    if len(datasets) == 1:
        return datasets[0]
    return concatenate_datasets(datasets)


def tokenize_dataset(dataset, tokenizer, max_seq_len: int):
    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_seq_len,
        )

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing training set",
    )
    return tokenized


def main():
    args = parse_args()

    from transformers import (
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )
    manifest = load_manifest(args.config)
    log_cuda_status("train_chain_node")
    node = get_node_by_id(manifest, args.node_id)
    train_data = node.get("train_data", {})
    include_ids = train_data.get("include", [])
    if not include_ids:
        raise ValueError(f"Node {args.node_id} does not define train_data.include.")

    dataset_sources = resolve_dataset_sources(manifest, include_ids)
    output_dir = args.output_dir or os.path.dirname(get_node_model_path(manifest, args.node_id))
    checkpoint_dir = os.path.join(output_dir, "checkpoint")
    if os.path.exists(checkpoint_dir) and os.listdir(checkpoint_dir) and not args.overwrite_output_dir:
        raise FileExistsError(
            f"Checkpoint directory already exists: {checkpoint_dir}. "
            "Pass --overwrite_output_dir to replace it."
        )

    ensure_dir(output_dir)
    ensure_dir(checkpoint_dir)

    parent_model_path = get_parent_model_path(manifest, args.node_id)
    train_args_cfg = node.get("train_args", {})
    max_seq_len = int(train_args_cfg.get("max_seq_len", 2048))
    num_train_epochs = float(train_args_cfg.get("epochs", 1))
    learning_rate = float(train_args_cfg.get("learning_rate", 2e-5))
    per_device_train_batch_size = int(train_args_cfg.get("batch_size", 1))
    gradient_accumulation_steps = int(train_args_cfg.get("gradient_accumulation_steps", 1))
    warmup_ratio = float(train_args_cfg.get("warmup_ratio", 0.0))
    weight_decay = float(train_args_cfg.get("weight_decay", 0.0))
    logging_steps = int(train_args_cfg.get("logging_steps", 10))
    save_steps = int(train_args_cfg.get("save_steps", 500))
    use_gradient_checkpointing = bool(train_args_cfg.get("gradient_checkpointing", True))
    fp16 = bool(train_args_cfg.get("fp16", False))
    bf16 = bool(train_args_cfg.get("bf16", not fp16))
    use_lora = bool(
        train_args_cfg.get("use_lora", False)
        or train_args_cfg.get("lora", {}).get("enabled", False)
    )

    prepared_jsonl = get_prepared_train_jsonl(manifest, args.node_id)
    if os.path.exists(prepared_jsonl):
        dataset_sources = [
            {"source": "jsonl", "path": prepared_jsonl, "text_field": "text"}
        ]

    dataset = load_text_datasets(dataset_sources)
    tokenizer = AutoTokenizer.from_pretrained(parent_model_path, cache_dir=args.cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized_dataset = tokenize_dataset(dataset, tokenizer, max_seq_len)
    model = load_causal_lm_for_training(parent_model_path, args.cache_dir, use_lora)
    model, using_lora = apply_lora_if_requested(model, train_args_cfg)
    model.config.use_cache = False
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()

    training_args = TrainingArguments(
        output_dir=checkpoint_dir,
        overwrite_output_dir=args.overwrite_output_dir,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        logging_steps=logging_steps,
        save_steps=save_steps,
        save_total_limit=1,
        report_to=[],
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=use_gradient_checkpointing,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    write_json(
        os.path.join(output_dir, "metadata.json"),
        {
            "node_id": args.node_id,
            "role": node.get("role"),
            "parent_id": node.get("parent_id"),
            "parent_model_path": parent_model_path,
            "checkpoint_path": checkpoint_dir,
            "train_data": {
                "include": include_ids,
                "resolved_sources": [
                    dataset_source_to_string(dataset_source)
                    for dataset_source in dataset_sources
                ],
                "exclude": train_data.get("exclude", []),
                "used_prepared_dataset": os.path.exists(prepared_jsonl),
            },
            "train_args": train_args_cfg,
            "using_lora": using_lora,
            "num_training_rows": len(dataset),
        },
    )


if __name__ == "__main__":
    main()
