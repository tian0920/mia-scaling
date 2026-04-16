[![arXiv Badge](https://img.shields.io/badge/arXiv-2411.00154-B31B1B)](https://arxiv.org/abs/2411.00154)
[![Hugging Face Badge](https://img.shields.io/badge/Hugging%20Face-data-FFAE10)](https://huggingface.co/collections/parameterlab/scaling-mia-data-and-results-67a0d354a6398cfba7feed00)
[![Hugging Face Badge](https://img.shields.io/badge/Hugging%20Face-results-FFAE10)](https://huggingface.co/datasets/parameterlab/scaling_mia_results)


![scaling up mia description](./assets/logos.png)


This repository includes the code to compute the membership inference attacks (MIA) scores and their aggregation using statistical methods to scale up MIA across the text data spectrum as described in our 2025 NAACL Findings paper "Scaling Up Membership Inference: When and How Attacks Succeed on Large Language Models." The precomputed MIA scores and all the results shown in the tables and figures of the paper are in the folder `results.`



Developed at [Parameter Lab](https://parameterlab.de/) with the support of [Naver AI Lab](https://clova.ai/en/ai-research).



![scaling up mia description](./assets/haritz-mia-teaser-v2.png)


> **Abstract**:
Membership inference attacks (MIA) attempt to verify the membership of a given data sample in the training set for a model. MIA has become relevant in recent years, following the rapid development of large language models (LLM). Many are concerned about the usage of copyrighted materials for training them and call for methods for detecting such usage.  However, recent research has largely concluded that current MIA methods do not work on LLMs. Even when they seem to work, it is usually because of the ill-designed experimental setup where other shortcut features enable ``cheating.''  In this work, we argue that MIA still works on LLMs, but only when multiple documents are presented for testing. We construct new benchmarks that measure the MIA performances at a continuous scale of data samples, from sentences (n-grams) to a collection of documents (multiple chunks of tokens).  To validate the efficacy of current MIA approaches at greater scales, we adapt a recent work on Dataset Inference (DI) for the task of binary membership detection that aggregates paragraph-level MIA features to enable document- and dataset-level MIA. This baseline achieves the first successful MIA on pre-trained and fine-tuned LLMs.



This repository provides:
* Code to run MIA attacks (`procompute_*.py` files)
* Code to run MIA aggregation (`{}_mia.py` files)
* Precomputed MIA attacks in `results/*/*/*/*/mia_members.json` and `mia_nonmembers.json`
* CSV files with the evaluation performance `results/*/*/*/*/*.csv`

## Reproducing the Experiments
This section will show you how to reproduce the experiments in our paper.

### Setup
First, install the requirements

```
conda create --name scaling_mia python=3.9
conda activate scaling_mia
pip install -r requirements.txt
```

This project is pinned for Python 3.9. Newer interpreters such as Python 3.13 will fail to resolve several legacy dependencies.

Now, download the results data. In this .zip file you will find all the results used to plot the graphs, the raw MIA scores from the MIA attacks and the source text data in HuggingFace Dataset format.

```
wget https://huggingface.co/datasets/haritzpuerto/scaling_mia/resolve/main/results.zip 
unzip results.zip
```

### Running MIA Attacks

You can run the MIA attacks for a collection of documents using:


```
python precompute_collection_mia_scores.py \
    --model_name EleutherAI/pythia-2.8b \
    --dataset_name haritzpuerto/the_pile_00_arxiv \
    --output_path $OUTPUT_PATH \
    --seed 42
```

This script will run `perplexity`, `ppl/lowercase_ppl`,  `ppl/zlib`, and `min-l` attacks on the first 2048 (context window) tokens of each document.

Similarly, to run the MIA attacks on a document for Document-MIA you can use:

```
python precompute_document_mia_scores.py \
    --model_name EleutherAI/pythia-2.8b \
    --dataset_name haritzpuerto/the_pile_00_arxiv \
    --output_path $OUTPUT_PATH \
    --seed 42
```

This script will split the documents into 2048-tokens paragraphs and will run `perplexity`, `ppl/lowercase_ppl`,  `ppl/zlib`, and `min-l` attacks on them.


### Running MIA aggregation

```
python collection_mia.py \
    --mia_path results/collection_mia/EleutherAI/pythia-6.9b/haritzpuerto/the_pile_00_arxiv/2048
```
This script will aggregate the MIA scores of each document to do MIA at the collection level.

```
python document_mia.py \
    --base_path results/doc_mia/EleutherAI
```

This script will run over all model sizes, datasets, and paragraph sizes and will conduct document-MIA by aggregating the MIA scores of each paragraph.

## Chain Evaluation

This repository now includes a chain-evaluation pipeline for scenarios such as `A -> B -> C`, where membership is always defined with respect to `A`'s private data and each downstream model is re-scored on the same attack set.

The added scripts are:

* `scripts/prepare_attack_sets.py`: normalize explicit member/non-member JSONL files.
* `scripts/precompute_document_scores_explicit.py`: compute document-level MIA features for an explicit attack set.
* `scripts/precompute_collection_scores_explicit.py`: compute collection-level MIA features for an explicit attack set.
* `scripts/prepare_training_data.py`: merge multi-source JSONL corpora, compute token counts, and truncate to a manifest-defined token budget.
* `scripts/train_chain_node.py`: fine-tune a node checkpoint from its parent model and declared training datasets.
* `scripts/run_document_aggregation.py`: aggregate document-level scores.
* `scripts/run_collection_aggregation.py`: aggregate collection-level scores.
* `scripts/run_chain_experiment.py`: manifest-driven batch runner for multiple nodes in a chain.
* `scripts/run_manifest_batch.py`: sequentially run a list of chain manifests and write per-manifest logs.
* `scripts/build_result_tables.py`: merge per-experiment transfer reports into publishable CSV tables.
* `scripts/plot_chain_results.py`: generate budget-scan and mechanism-comparison figures.
* `scripts/run_results_suite.py`: run the table builder and plotting scripts together.
* `scripts/summarize_transfer.py`: summarize `M_A`, `M_B`, `M_C`, and baseline transfer results into a single report.

An example manifest is provided in `chain_experiments/manifests/example_chain_experiment.json`.

The chain runner now supports a `prepare_train_data` stage before `train`. Each node declares `parent_id`, `train_data.include`, `train_data.sampling_strategy`, and either `train_data.max_train_tokens` or `train_data.match_train_tokens_to`. This lets you merge multi-source corpora and match training budgets across baselines at the token level before continued fine-tuning into the node `model_path`.

To bootstrap the local corpora required by the chain manifests, you can generate them directly from Hugging Face The Pile subsets:

```bash
python scripts/generate_chain_corpora.py \
  --config chain_experiments/manifests/chain_pythia28b_ws_main_v1.json
```

The default scheme is:

* `A_private`: `parameterlab/scaling_mia_the_pile_00_arxiv` validation split
* `B_delta`: `parameterlab/scaling_mia_the_pile_00_wiki` validation split
* `C_delta`: `parameterlab/scaling_mia_the_pile_00_Github` validation split
* `A_nonmembers`: `parameterlab/scaling_mia_the_pile_00_arxiv` test split

The script writes both the local training corpora under `chain_experiments/data/corpora/*` and the attack sets expected by `privacy_target.members_path` and `privacy_target.nonmembers_path`.

Training datasets in the manifest can come from either local JSONL files or Hugging Face datasets. Local JSONL remains the default:

```json
{
  "dataset_id": "A_private",
  "path": "chain_experiments/data/corpora/A_private/members.jsonl"
}
```

To stream a public corpus such as The Pile directly from Hugging Face, use:

```json
{
  "dataset_id": "public_base",
  "source": "huggingface",
  "dataset_name": "haritzpuerto/the_pile_00_arxiv",
  "split": "train",
  "text_field": "text"
}
```

If `text_field` is omitted it defaults to `text`. During `prepare_train_data`, Hugging Face rows are normalized into the same JSONL format used by local corpora.

## Cite

If you find our work useful, please consider citing it using the following citation:

```
@inproceedings{puerto-etal-2025-scaling,
    title = "Scaling Up Membership Inference: When and How Attacks Succeed on Large Language Models",
    author = "Puerto, Haritz  and
      Gubri, Martin  and
      Yun, Sangdoo  and
      Oh, Seong Joon",
    editor = "Chiruzzo, Luis  and
      Ritter, Alan  and
      Wang, Lu",
    booktitle = "Findings of the Association for Computational Linguistics: NAACL 2025",
    month = apr,
    year = "2025",
    address = "Albuquerque, New Mexico",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-naacl.234/",
    doi = "10.18653/v1/2025.findings-naacl.234",
    pages = "4165--4182",
    ISBN = "979-8-89176-195-7",
    abstract = "Membership inference attacks (MIA) attempt to verify the membership of a given data sample in the training set for a model. MIA has become relevant in recent years, following the rapid development of large language models (LLM). Many are concerned about the usage of copyrighted materials for training them and call for methods for detecting such usage. However, recent research has largely concluded that current MIA methods do not work on LLMs. Even when they seem to work, it is usually because of the ill-designed experimental setup where other shortcut features enable ``cheating.'' In this work, we argue that MIA still works on LLMs, but only when multiple documents are presented for testing. We construct new benchmarks that measure the MIA performances at a continuous scale of data samples, from sentences (n-grams) to a collection of documents (multiple chunks of tokens). To validate the efficacy of current MIA approaches at greater scales, we adapt a recent work on Dataset Inference (DI) for the task of binary membership detection that aggregates paragraph-level MIA features to enable document- and dataset-level MIA. This baseline achieves the first successful MIA on pre-trained and fine-tuned LLMs."
}
```

## Credits
The precompute MIA scripts are based on the code from https://github.com/swj0419/detect-pretrain-code.

This work was supported by the NAVER corporation.


## Disclaimer

> This repository contains experimental software and is published for the sole purpose of giving additional background details on the respective publication. 

✉️ Contact person: Haritz Puerto, haritz.puerto@tu-darmstadt.de

https://www.parameterlab.de/

Don't hesitate to send us an e-mail or report an issue if something is broken (and it shouldn't be) or if you have further questions.
