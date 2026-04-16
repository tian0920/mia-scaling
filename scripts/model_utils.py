import os

import torch
from transformers import AutoModelForCausalLM

try:
    from scripts.device_utils import get_model_dtype
except ImportError:
    from device_utils import get_model_dtype


def is_peft_checkpoint(model_path: str) -> bool:
    return os.path.exists(os.path.join(model_path, "adapter_config.json"))


def load_causal_lm_for_inference(model_name_or_path: str, cache_dir: str):
    if is_peft_checkpoint(model_name_or_path):
        from peft import PeftConfig, PeftModel

        peft_config = PeftConfig.from_pretrained(model_name_or_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            peft_config.base_model_name_or_path,
            return_dict=True,
            device_map="auto",
            torch_dtype=get_model_dtype(),
            cache_dir=cache_dir,
        )
        model = PeftModel.from_pretrained(base_model, model_name_or_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            return_dict=True,
            device_map="auto",
            torch_dtype=get_model_dtype(),
            cache_dir=cache_dir,
        )
    model.eval()
    return model


def load_causal_lm_for_training(model_name_or_path: str, cache_dir: str, use_lora: bool):
    if is_peft_checkpoint(model_name_or_path):
        from peft import PeftConfig, PeftModel

        peft_config = PeftConfig.from_pretrained(model_name_or_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            peft_config.base_model_name_or_path,
            cache_dir=cache_dir,
            torch_dtype=get_model_dtype(),
        )
        return PeftModel.from_pretrained(base_model, model_name_or_path, is_trainable=use_lora)

    return AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
        torch_dtype=get_model_dtype() if use_lora else None,
    )


def apply_lora_if_requested(model, train_args_cfg):
    lora_cfg = train_args_cfg.get("lora", {})
    use_lora = bool(train_args_cfg.get("use_lora", False) or lora_cfg.get("enabled", False))
    if not use_lora:
        return model, False

    from peft import LoraConfig, TaskType, get_peft_model

    if hasattr(model, "peft_config"):
        model.print_trainable_parameters()
        return model, True

    target_modules = lora_cfg.get("target_modules", ["query_key_value", "dense"])
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=int(lora_cfg.get("r", 8)),
        lora_alpha=int(lora_cfg.get("alpha", 16)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=target_modules,
        bias=lora_cfg.get("bias", "none"),
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model, True
