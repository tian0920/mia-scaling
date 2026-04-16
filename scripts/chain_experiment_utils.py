import json
import os
from typing import Any, Dict, Iterable, List


def load_manifest(path: str) -> Dict[str, Any]:
    _, ext = os.path.splitext(path)
    ext = ext.lower()
    with open(path, "r", encoding="utf-8") as f:
        if ext == ".json":
            return json.load(f)
        if ext in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError(
                    "YAML manifest requested but PyYAML is not installed. "
                    "Use a JSON manifest or install pyyaml."
                ) from exc
            return yaml.safe_load(f)
    raise ValueError(f"Unsupported manifest extension: {ext}")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _normalize_dataset_source(dataset_id: str, dataset_cfg: Dict[str, Any]) -> Dict[str, Any]:
    if "source" not in dataset_cfg:
        if "path" in dataset_cfg:
            return {
                "dataset_id": dataset_id,
                "source": "jsonl",
                "path": dataset_cfg["path"],
                "text_field": dataset_cfg.get("text_field", "text"),
            }
        raise ValueError(
            f"Dataset {dataset_id} must define either 'path' or 'source' in the manifest."
        )

    source = dataset_cfg["source"]
    if source == "jsonl":
        path = dataset_cfg.get("path")
        if not path:
            raise ValueError(f"Dataset {dataset_id} with source=jsonl must define 'path'.")
        return {
            "dataset_id": dataset_id,
            "source": "jsonl",
            "path": path,
            "text_field": dataset_cfg.get("text_field", "text"),
        }

    if source == "huggingface":
        dataset_name = dataset_cfg.get("dataset_name")
        if not dataset_name:
            raise ValueError(
                f"Dataset {dataset_id} with source=huggingface must define 'dataset_name'."
            )
        return {
            "dataset_id": dataset_id,
            "source": "huggingface",
            "dataset_name": dataset_name,
            "dataset_config_name": dataset_cfg.get("dataset_config_name"),
            "split": dataset_cfg.get("split", "train"),
            "text_field": dataset_cfg.get("text_field", "text"),
            "streaming": bool(dataset_cfg.get("streaming", False)),
        }

    raise ValueError(f"Unsupported dataset source for {dataset_id}: {source}")


def dataset_source_to_string(dataset_source: Dict[str, Any]) -> str:
    source = dataset_source["source"]
    if source == "jsonl":
        return dataset_source["path"]
    if source == "huggingface":
        config_name = dataset_source.get("dataset_config_name")
        config_suffix = f"/{config_name}" if config_name else ""
        split = dataset_source.get("split", "train")
        return f"hf://{dataset_source['dataset_name']}{config_suffix}[{split}]"
    raise ValueError(f"Unsupported dataset source: {source}")


def load_rows_from_dataset_source(dataset_source: Dict[str, Any]) -> List[Dict[str, Any]]:
    source = dataset_source["source"]
    if source == "jsonl":
        return read_jsonl(dataset_source["path"])

    if source == "huggingface":
        from datasets import load_dataset

        load_kwargs = {
            "path": dataset_source["dataset_name"],
            "split": dataset_source.get("split", "train"),
            "streaming": dataset_source.get("streaming", False),
        }
        config_name = dataset_source.get("dataset_config_name")
        if config_name:
            load_kwargs["name"] = config_name
        ds = load_dataset(**load_kwargs)
        text_field = dataset_source.get("text_field", "text")
        rows: List[Dict[str, Any]] = []
        for row in ds:
            if text_field not in row:
                raise ValueError(
                    f"Hugging Face dataset {dataset_source_to_string(dataset_source)} "
                    f"does not contain the text field '{text_field}'."
                )
            normalized_row = dict(row)
            if text_field != "text":
                normalized_row["text"] = row[text_field]
            rows.append(normalized_row)
        return rows

    raise ValueError(f"Unsupported dataset source: {source}")


def write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_text_record(
    row: Dict[str, Any],
    default_split: str,
    default_owner: str,
) -> Dict[str, Any]:
    if "text" not in row:
        raise ValueError("Every input row must contain a 'text' field.")
    sample_id = row.get("sample_id") or row.get("id")
    normalized = {
        "sample_id": sample_id,
        "text": row["text"],
        "source_dataset": row.get("source_dataset"),
        "split": row.get("split", default_split),
        "owner": row.get("owner", default_owner),
        "doc_type": row.get("doc_type", "document"),
        "meta": row.get("meta", {}),
    }
    normalized["meta"].setdefault("length_chars", len(normalized["text"]))
    return normalized


def get_output_root(manifest: Dict[str, Any]) -> str:
    output = manifest.get("output", {})
    return output.get("root_dir", "chain_experiments")


def get_experiment_id(manifest: Dict[str, Any]) -> str:
    return manifest["experiment"]["id"]


def get_nodes(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    nodes = list(manifest.get("chain", {}).get("nodes", []))
    nodes.extend(manifest.get("baselines", []))
    return nodes


def get_node_by_id(manifest: Dict[str, Any], node_id: str) -> Dict[str, Any]:
    for node in get_nodes(manifest):
        if node["node_id"] == node_id:
            return node
    raise KeyError(f"Unknown node_id: {node_id}")


def get_node_model_path(manifest: Dict[str, Any], node_id: str) -> str:
    node = get_node_by_id(manifest, node_id)
    model_path = node.get("model_path")
    if not model_path:
        exp_id = get_experiment_id(manifest)
        root_dir = get_output_root(manifest)
        model_path = os.path.join(root_dir, "models", exp_id, node_id, "checkpoint")
    return model_path


def get_base_model_path(manifest: Dict[str, Any]) -> str:
    return manifest["base_model"]["name_or_path"]


def get_parent_model_path(manifest: Dict[str, Any], node_id: str) -> str:
    node = get_node_by_id(manifest, node_id)
    parent_id = node.get("parent_id")
    if not parent_id:
        raise ValueError(f"Node {node_id} does not define parent_id.")
    if parent_id == manifest["base_model"]["model_id"]:
        return get_base_model_path(manifest)
    return get_node_model_path(manifest, parent_id)


def resolve_dataset_sources(manifest: Dict[str, Any], dataset_ids: List[str]) -> List[Dict[str, Any]]:
    datasets = manifest.get("datasets", {})
    sources: List[Dict[str, Any]] = []
    for dataset_id in dataset_ids:
        if dataset_id not in datasets:
            raise KeyError(f"Unknown dataset_id in manifest: {dataset_id}")
        sources.append(_normalize_dataset_source(dataset_id, datasets[dataset_id]))
    return sources


def collect_missing_manifest_inputs(
    manifest: Dict[str, Any],
    stages: List[str] = None,
) -> List[str]:
    requested_stages = set(stages or [])
    check_training_inputs = not requested_stages or bool(
        requested_stages.intersection({"prepare_train_data", "train"})
    )
    check_scoring_inputs = not requested_stages or bool(
        requested_stages.intersection({"document_scores", "collection_scores"})
    )

    missing: List[str] = []
    if check_training_inputs:
        datasets = manifest.get("datasets", {})
        for dataset_id, dataset_cfg in datasets.items():
            dataset_source = _normalize_dataset_source(dataset_id, dataset_cfg)
            if dataset_source["source"] == "jsonl" and not os.path.exists(dataset_source["path"]):
                missing.append(f"dataset:{dataset_id}:{dataset_source['path']}")

    if check_scoring_inputs:
        privacy_target = manifest.get("privacy_target", {})
        for label, key in (
            ("members", "members_path"),
            ("nonmembers", "nonmembers_path"),
        ):
            path = privacy_target.get(key)
            if not path:
                missing.append(f"privacy_target:{label}:<missing path in manifest>")
                continue
            if not os.path.exists(path):
                missing.append(f"privacy_target:{label}:{path}")

    return missing


def format_missing_manifest_inputs(missing_paths: List[str]) -> str:
    detail_lines = [f"  - {path}" for path in missing_paths]
    return "Manifest inputs are missing:\n" + "\n".join(detail_lines)


def get_prepared_train_dir(manifest: Dict[str, Any], node_id: str) -> str:
    root_dir = get_output_root(manifest)
    exp_id = get_experiment_id(manifest)
    return os.path.join(root_dir, "data", "prepared", exp_id, "train_sets", node_id)


def get_prepared_train_jsonl(manifest: Dict[str, Any], node_id: str) -> str:
    return os.path.join(get_prepared_train_dir(manifest, node_id), "train.jsonl")


def get_prepared_train_metadata(manifest: Dict[str, Any], node_id: str) -> str:
    return os.path.join(get_prepared_train_dir(manifest, node_id), "metadata.json")
