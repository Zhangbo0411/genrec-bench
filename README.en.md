# Benchmarking Three Recommender Systems: SASRec / TIGER / MiniOneRec

English | [中文](README.md)

Under the same item catalog (3,675 items), temporal split and evaluator, this repository compares the traditional ID-scoring paradigm (SASRec) with two generative recommendation paths — semantic-ID generation (TIGER) and language-model-based generation (MiniOneRec, following OneRec). The former scores every item in the vocabulary directly; the latter two recast recommendation as generation: TIGER first quantizes each item into a semantic ID of several code words with an RQ-VAE and then generates the target item's semantic ID with an encoder-decoder, while MiniOneRec uses a pretrained language model as the backbone and generates semantic IDs directly as tokens. The data is the `Industrial_and_Scientific` subset of Amazon Reviews 2023, with a single seed. Training and evaluation code, sanitized experiment records and figures are all in this repository.

## At a glance

![Recall and NDCG on the test set for four configurations](figures/fig1_main_results.svg)

- **Ranking quality**: full-parameter MiniOneRec is close to SASRec d256 after SFT (NDCG@10 0.1061 vs 0.1080) and rises to 0.1131 after GRPO, the highest of the four configurations; TIGER d128 is 0.0964.
- **Where the gains come from**: relative to SASRec, the SFT + RL gain concentrates on torso and tail items, with a small drop on head items (see [Question 1](#question-1-where-do-the-gains-concentrate)).
- **Compute cost**: MiniOneRec has about 196× the parameters of SASRec, about 5,900× the cumulative training accelerator-hours, and about 93× the single-request P50 latency (see [Cost and inference latency](#cost-and-inference-latency)).

## What I did

Upstream [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) provides the dataset, semantic-ID codebook and SFT + GRPO training recipe; the rest of this repository is my own work.

| Module | Content | Code and tests |
|---|---|---|
| Unified data and evaluation | One item numbering and split; full-catalog candidates with no negative sampling; strata by item popularity, history length and cold/warm users; per-sample and per-user-equal metrics; validity and duplicate checks for generated results | [recbench/data.py](code/recbench/data.py), [recbench/evaluator.py](code/recbench/evaluator.py) |
| SID collision resolution | 15 colliding three-level SID groups in the official codebook: identical titles are merged, different titles get an extra fourth-level code; 3,686 items reduced to 3,675 | [recbench/official.py](code/recbench/official.py) (`resolve_collisions`), [test_semid.py](code/tests/test_semid.py) |
| SASRec and TIGER reimplementation | Models and training pipelines implemented from the papers, sharing the data loading and evaluator; TIGER uses trie-constrained beam search so only valid items are generated | [code/sasrec/](code/sasrec/), [code/tiger/](code/tiger/), [trie.py](code/tiger/trie.py) |
| MiniOneRec SFT and GRPO | Four SFT tasks, layer freezing and LoRA as two trainable scopes, group-wise ranking reward, KL penalty and reference-model synchronization | [code/minionerec/](code/minionerec/), [test_minionerec.py](code/tests/test_minionerec.py), [test_minionerec_rl.py](code/tests/test_minionerec_rl.py) |
| Capacity sweep and model selection | Four widths each for SASRec and TIGER; the selection rule reads validation metrics only | [benchmark.py](scripts/benchmark.py), [collect_capacity.py](scripts/collect_capacity.py) |
| Cost and uncertainty | Training accelerator-hours, inference latency and throughput; paired bootstrap intervals resampling whole users | [cost.py](code/recbench/cost.py), [check_predictions.py](scripts/check_predictions.py) |
| Reproduction and CI | Replay any recorded run from the snapshot; rebuild result tables and figures offline; CI runs unit tests on CPU and verifies the reports rebuild | [reproduce.py](scripts/reproduce.py), [collect_results.py](scripts/collect_results.py), [make_figures.py](scripts/make_figures.py), [tests.yml](.github/workflows/tests.yml) |

Two issues surfaced only in specific configurations and were fixed during development: training LoRA alone while freezing the embeddings of the newly added SID tokens leaves the model at chance level, so the SID rows must be unfrozen and the learning rate raised; the reference and policy parameters were paired by position, which breaks once LoRA adds parameters, and are now paired by name. The corresponding tests are `test_lora_trains_new_sid_embedding_rows` in [test_minionerec.py](code/tests/test_minionerec.py) and `test_sync_ref_mixup` in [test_minionerec_rl.py](code/tests/test_minionerec_rl.py).

## Setup

### Data

The `Industrial_and_Scientific` time-window subset of Amazon Reviews 2023. The raw catalog has 3,686 items, reduced to 3,675 after SID collision resolution; training has 36,259 prediction targets, validation 4,532 samples and test 4,533 samples, with a history length cap of 10. The data is downloaded from the pinned upstream revision and verified by SHA-256 by [prepare_data.py](scripts/prepare_data.py).

### Background: the traditional paradigm and two generative paths

- **Traditional recommendation: ID scoring (SASRec)**: an item is an ID in a vocabulary, and the model outputs a score distribution over that vocabulary. Training and inference are cheap, but each item's representation must be learned from data alone, so long-tail items are hard to learn well.
- **Generative path 1: semantic-ID generation (TIGER)**: an embedding of the item text trains an RQ-VAE that quantizes each item layer by layer into a tuple of codes (e.g. `<a_12><b_45><c_7>`), and an encoder-decoder then generates the target item's semantic ID. Semantically similar items share prefix codes, and decoding can be constrained by a prefix trie so only valid items are generated.
- **Generative path 2: language-model-based generation (OneRec family, MiniOneRec)**: as represented by OneRec, this path applies a pretrained language model directly to generative recommendation. MiniOneRec, compared in this study, follows this path: with Qwen2.5-0.5B as the backbone, semantic IDs are added to the vocabulary as new tokens; SFT jointly trains history→SID, title→SID, SID→title and history→target title, and GRPO then continues optimizing the recommendation task. This experiment uses the upstream semantic IDs and resolves colliding items uniformly.

### The three systems

| Method | Prediction | Parameters |
|---|---|---:|
| SASRec d256 | Scores all item vectors | 2.52 M |
| TIGER d128 | Encoder and decoder generate a semantic ID | 1.93 M |
| MiniOneRec | Generates a semantic ID with Qwen2.5-0.5B | 494.29 M |

### Evaluation protocol

- Each sample predicts one item; the candidate space is all 3,675 items, with no negative sampling and repeat purchases allowed. SASRec scores exactly; TIGER and MiniOneRec use prefix-trie-constrained beam search at evaluation beam width 20.
- All three methods use the [same evaluator](code/recbench/evaluator.py) for Recall and NDCG with K = 5, 10, 20. With a single target, Recall equals hit rate; a hit at rank r gives NDCG 1 / log₂(r + 1), and a miss gives 0. Invalid IDs do not count as hits, duplicate items only count at their first occurrence, and invalidity and duplicate rates are reported separately.
- Test samples are averaged per sample, with a user-equal result reported alongside. A cold user is one not seen during training who still has a non-empty history at test time; item popularity depends only on training interactions, and items unseen in training are reported separately.
- The three models use the same test histories. During training SASRec predicts in chunks, while the other two use per-target sliding windows; for 4,014 training targets (about 11.1%) SASRec sees a shorter context. The optional `--train_context windows` aligns training histories, and the tables report the original chunked results. See the [detailed protocol](NOTES.md).

## Main results

| Configuration | valid NDCG@10 | test Recall@10 | test NDCG@10 | User-equal NDCG@10 | Cumulative training accelerator-hours |
|---|---:|---:|---:|---:|---:|
| SASRec d256 | 0.1169 | 0.1496 | 0.1080 | 0.0707 | 0.00101 |
| TIGER d128 | 0.1031 | 0.1383 | 0.0964 | 0.0620 | 0.01840 |
| MiniOneRec SFT | 0.1164 | 0.1482 | 0.1061 | 0.0680 | 1.89355 |
| MiniOneRec SFT + RL | 0.1213 | 0.1518 | 0.1131 | 0.0731 | 5.91461 |

**Selection rule**: validation NDCG@10. Each run first selects a checkpoint; SASRec and TIGER then select a configuration out of four widths. MiniOneRec is fixed to full-parameter training in the main table, with other fine-tuning scopes reported separately. Earlier versions inspected the test set when choosing widths; this table reorganizes the same historical records under the validation rule and is a retrospective analysis. See the [width sweep](results/capacity.md) and [all 23 runs](results/summary.md).

**Paired per-user comparison** covers 1,987 test users. Full-parameter SFT + RL increases NDCG@10 over SFT by 0.00706 with a 95% bootstrap interval of [0.00316, 0.01089]; Recall@10 increases by 0.00353 with interval [−0.00342, 0.01019], which contains zero. The NDCG@10 gain over SASRec is 0.00511 with interval [0.00053, 0.00968]. These intervals only reflect test-user sampling variation for the given models; they do not cover training randomness or selection bias. [Statistical details](NOTES.md) · [Interval data](results/paired.json)

### Cost and inference latency

![Parameters and cumulative training accelerator-hours](figures/fig7_compute.svg)

Training accelerator-hours are training-loop time multiplied by the number of cards used, excluding validation, final evaluation and timing. SASRec, TIGER and SFT each use one card; RL uses eight. The RL stage consumes 4.02106 accelerator-hours, and the cumulative value also includes SFT. Training time excludes upstream pretraining and codebook generation.

| Configuration | Single-request P50 / P95 (ms) | Latency measurements | Throughput batch size | Samples/s |
|---|---:|---:|---:|---:|
| SASRec d256 | 2.40 / 2.42 | 200 | 256 | 98,186.3 |
| TIGER d128 | 42.72 / 42.96 | 50 | 256 | 3,561.9 |
| MiniOneRec SFT | 213.05 / 215.06 | 20 | 64 | 123.9 |
| MiniOneRec SFT + RL | 222.89 / 223.47 | 20 | 64 | 121.9 |

These are historical single-card offline measurements, including input construction and Top-20 output, excluding network and serving queues. Even though RL is trained on multiple cards, single-request timing uses one card. Batch size, sampling pool and number of measurements differ between models, so throughput is not directly comparable at equal batch size; MiniOneRec's P95 is based on only 20 measurements. See [cost details](NOTES.md) and the [full records](results/summary.csv).

## Three questions

### Question 1: Where do the gains concentrate?

![Strata by target popularity, history length and whether the user was seen in training](figures/fig4_strata.svg)

| test NDCG@10 | Head | Torso | Tail | New items | Cold users | Warm users |
|---|---:|---:|---:|---:|---:|---:|
| Samples | 1,847 | 874 | 1,665 | 147 | 1,815 | 2,718 |
| SASRec d256 | 0.2267 | 0.0529 | 0.0149 | 0 | 0.1551 | 0.0766 |
| TIGER d128 | 0.2116 | 0.0378 | 0.0079 | 0 | 0.1450 | 0.0640 |
| MiniOneRec SFT | 0.2204 | 0.0514 | 0.0172 | 0.0024 | 0.1512 | 0.0759 |
| MiniOneRec SFT + RL | 0.2235 | 0.0650 | 0.0247 | 0.0145 | 0.1630 | 0.0798 |

Relative to SASRec, SFT + RL increases NDCG@10 by 0.0098 on tail items and 0.0121 on torso items, and decreases it by 0.0032 on head items. Counting Top-10 hits, head drops by 37, torso gains 9, tail gains 35 and new items gain 3, for a total rising from 678 to 688. New items have only 147 samples. Cold/warm user groups overlap with item groups, so their gains cannot be added. The history length cap is 10, so the 10–19 bucket in the figure contains only samples of length 10.

### Question 2: What does widening the model change?

![Width versus validation and test NDCG](figures/fig5_capacity_law.svg)

![Validation curves for each width](figures/fig6_capacity_curves.svg)

The sweep fixes depth, batch size, learning rate and dropout, and adjusts the number of attention heads with width. SASRec peaks on validation at d256; TIGER peaks at d128, and although its d256 test score of 0.1030 is higher, d128 is still selected by the validation rule. Wider configurations tend to reach their validation peak earlier. The sweep does not cover 494 M capacity and does not retune the learning rate per width, so it cannot establish that data volume has become the bottleneck.

### Question 3: On which configurations do we observe RL gains?

![Trainable parameter share and change after adding RL](figures/fig2_capacity.svg)

| Trainable scope for SFT and RL | Share | SFT NDCG@10 | SFT + RL NDCG@10 | Difference | Best validation step |
|---|---:|---:|---:|---:|---:|
| LoRA r8 q/v + SID | 0.21% | 0.1029 | 0.1029 | 0 | 0 |
| LoRA r32 qkvo + SID | 0.97% | 0.1033 | 0.1042 | +0.0009 | 2,268 |
| Last 4 layers + SID | 12.17% | 0.1022 | 0.1022 | 0 | 0 |
| Last 12 layers + SID | 36.31% | 0.1073 | 0.1121 | +0.0048 | 2,268 |
| Full parameters | 100% | 0.1061 | 0.1131 | +0.0071 | 2,268 |

Differences are computed from unrounded values. RL selects among steps 0, 1,134 and 2,268 on validation; a best step of 0 means falling back to the SFT starting point, and a zero gain in the table means the selected checkpoint is the same. The last-12-layers configuration reaches validation NDCG@10 of 0.1230, above the full-parameter 0.1213. The main table shows the fixed full-parameter route.

![Validation performance at three evaluation points during training](figures/fig3_rl_curves.svg)

![Group hit rate and KL smoothed over 20 log points](figures/fig8_rl_dynamics.svg)

`hit@16` is the share of groups whose 16 distinct candidates contain the target; with a single target, a group has at most one correct candidate. Hit groups usually have non-zero within-group advantages, while groups with no hit have all-zero rewards. The mean group hit rates over 227 logged points are 0.9409 for the last-4-layers configuration and 0.4451 for full parameters, and the share of non-zero-advantage groups in the corresponding records matches the group hit rate. A high hit rate alone does not prove training saturation, vanishing advantage or KL-dominated updates.

Two additional exploratory comparisons: the SFT scores for LoRA r8 with frozen versus trained SID embeddings are 0.0015 and 0.1029, with the learning rate also changed from 0.0003 to 0.001; removing `seq2title` changes the SFT score from 0.1061 to 0.1038 and the aligned samples per epoch from 43,580 to 7,321. Both comparisons change other factors at the same time; [single-variable ablations](NOTES.md) can test them later.

## Quick start (CPU)

Run the commands below from the repository root with Python 3.11. To only rebuild the published figures, skip to [Reproduction](#reproduction).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
python -m pip install -r requirements/cpu.txt
python scripts/prepare_data.py
python scripts/reproduce.py r5k_sasrec_s42 --device cpu
python scripts/collect_results.py --runs_dir runs
```

The preparation script downloads the 5 missing files from the pinned upstream revision, verifies their SHA-256 and exports the codebook; pass `--offline` when the inputs are already present. Read the [third-party notices](THIRD_PARTY_NOTICES.md) before fetching.

This example uses d64; the main table uses d256. In one run on CPU with four threads and PyTorch 2.5.1+cpu, it took about 206 seconds, the best epoch was 33, and test Recall@10 was 0.1427 and NDCG@10 was 0.1026; results and runtime vary with the environment. A run directory contains `best.pt`, `test_topk.npy`, `results.json` and `log.jsonl`, and the summary is written to `runs/report/summary.md`. For a repeated experiment add `--out runs/another` to the reproduction script and use the same directory when collecting results.

## Reproduction

### Rebuilding results and the eight figures offline

Run in a Python 3.11 environment. This only reads the [sanitized experiment records](results/snapshot/) and needs no training data, weights or PyTorch.

```bash
python -m pip install -r requirements/plots.txt
python scripts/collect_results.py
python scripts/collect_capacity.py
python scripts/make_figures.py
```

This generates [summary.csv](results/summary.csv), [summary.md](results/summary.md), [capacity.md](results/capacity.md) and eight SVGs. For new training only run `python scripts/collect_results.py --runs_dir runs`; the script discovers results in any direct subdirectory, exits when no valid records are found and preserves the existing summary. Rebuilding the full set of figures requires the complete sweep and RL logs.

### Training the main table

Use a separate Python 3.11 virtual environment, install the matching PyTorch 2.5.1 accelerator build for your machine, then install the remaining dependencies. Before training, prepare the [Qwen2.5-0.5B base weights](https://huggingface.co/Qwen/Qwen2.5-0.5B) and tokenizer; SASRec and TIGER do not need Qwen. Run the commands below from the project root.

```bash
python -m pip install -r requirements.txt
python -m pip check
python scripts/prepare_data.py
python scripts/reproduce.py
python scripts/reproduce.py r5k_scale_sas_d256_s42
python scripts/reproduce.py r5k_tiger_off_s42
export QWEN_DIR=/path/to/Qwen2.5-0.5B
python scripts/reproduce.py r5k_mor_off_s42
python scripts/reproduce.py r5k_morrl_off_s42
python scripts/collect_results.py --runs_dir runs
```

`reproduce.py --help` lists all configurations; append `--dry-run` to a run name to preview the actual command. Historical RL used 8 cards, 32 prompts per global step and group size 16; adding `--rl-cards 1` runs on a single card, which may change runtime, peak memory and numerical trajectories. Full-parameter SFT peaked at about 36.8 GiB and the RL main process at about 16.6 GiB. The reproduction script reads `--align_ratio 0 --skip_zero_adv 0 --kl_cap 0` from the records, for two epochs totaling 2,268 steps; LoRA runs automatically select `best_merged.pt`.

### Local tests

```bash
python -m pip install -r requirements/test.txt
cd code
python -m unittest tests.test_semid tests.test_sasrec tests.test_tiger tests.test_reproduction
python -m unittest tests.test_minionerec
python -m unittest tests.test_minionerec_rl
```

Install the CPU dependencies first; weight-dependent tests also need the full dependencies and `QWEN_DIR`. Run the two MiniOneRec modules one at a time and allow about 20 GiB of memory and sufficient temporary disk space. Cases that need weights are skipped when no weights are configured. Distributed tests need a local loopback port.

## Repository structure

- [code/](code/): data loading, evaluation, codebook, models and unit tests.
- [scripts/](scripts/): data preparation, training reproduction, result collection, prediction checking and plotting.
- [results/](results/): experiment records and summaries; figures are in [figures/](figures/).
- `data/official/` and `artifacts/semid_official/` are generated locally by the data preparation script.

## Known limitations

Only one category, one time window and one training seed (42) are reported. The history length cap is 10, and conclusions are limited to this offline protocol. User-paired intervals are not a substitute for independent data. The effects of pretraining, semantic IDs, model size and the extra alignment tasks are not separately identified. Inference numbers apply only to this hardware and measurement setup.

## Relation to upstream work and citation

This repository uses the publicly released dataset, semantic-ID codebook and training recipe (SFT + GRPO) of [MiniOneRec](https://github.com/AkaliKong/MiniOneRec), and adds three things on top: bringing SASRec and TIGER into the same evaluation protocol, a capacity sweep (see Question 2), and stratum-based analysis of the results (see Question 1). All three models are reimplemented from their papers without copying the reference implementations; they share one data loader and evaluator so the protocol is consistent.

If the results here are useful to you, please cite the upstream work first:

```bibtex
@article{minionerec2025,
  title  = {MiniOneRec: An Open-Source Framework for Scaling Generative Recommendation},
  author = {Kong, Xiaoyu and Sheng, Leheng and Tan, Junfei and Chen, Yuxin and Wu, Jiancan and Zhang, An and Wang, Xiang and He, Xiangnan},
  year   = {2025},
  eprint = {2510.24431},
  archivePrefix = {arXiv}
}

@inproceedings{kang2018sasrec,
  title     = {Self-Attentive Sequential Recommendation},
  author    = {Kang, Wang-Cheng and McAuley, Julian},
  booktitle = {IEEE ICDM},
  year      = {2018}
}

@inproceedings{rajput2023tiger,
  title     = {Recommender Systems with Generative Retrieval},
  author    = {Rajput, Shashank and others},
  booktitle = {NeurIPS},
  year      = {2023}
}
```

Sources and licenses for the data, upstream semantic IDs, embeddings and model weights are in the [third-party notices](THIRD_PARTY_NOTICES.md). The code in this project is under the [MIT license](LICENSE).
