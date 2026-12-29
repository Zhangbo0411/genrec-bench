# Is Generative Recommendation Better Than Traditional Recommendation? A Unified Evaluation of SASRec, TIGER, and MiniOneRec

[简体中文](README.md) | **English**

Generative recommendation reframes next-item prediction as the generation of semantic IDs or text. Two approaches have emerged: semantic ID generation, exemplified by TIGER, and generation with pretrained language models, exemplified by OneRec and MiniOneRec. Using the same catalog of 3,675 items, the same chronological split, and the same evaluator, we compare SASRec, a conventional item-ID scoring model, with a representative of each generative approach. We ask three questions: Where do the gains come from? Can a wider SASRec match MiniOneRec, or does increasing parameter count alone fall short? And how well does the pretrained language model perform when different subsets of its parameters are fine-tuned? The data come from the `Industrial_and_Scientific` subset of Amazon Reviews 2023.

## Background

**The conventional approach: scoring item IDs.** Most sequential recommenders treat each item as a vocabulary entry, learn an embedding for it, and score items across the vocabulary. GRU4Rec (Hidasi et al., 2016) uses an RNN to model sessions; SASRec (Kang & McAuley, 2018) uses causal self-attention to predict the next item. SASRec is inexpensive to train and run, but its item representations come only from interactions. It therefore struggles to learn representations for sparse long-tail and cold-start items and cannot use item text or pretrained language knowledge. Generative recommenders instead generate item identifiers token by token, making it possible to incorporate text semantics and pretrained knowledge.

- **Approach 1: semantic ID generation (TIGER and related models).** TIGER (Rajput et al., 2023) trains an RQ-VAE (Lee et al., 2022) on item text embeddings, quantizing each item into a tuple of codewords (e.g., `<a_12><b_45><c_7>`). An encoder–decoder then generates the target item's semantic ID (SID). Similar items can share prefix codewords, and trie-constrained decoding ensures that only valid catalog items are generated. LC-Rec (Zheng et al., 2024) further combines semantic IDs with language models.
- **Approach 2: generation with language models (P5, OneRec, MiniOneRec, and related models).** P5 (Geng et al., 2022) casts multiple recommendation tasks as text-to-text generation. OneRec (Deng et al., 2025) unifies generative retrieval and ranking and optimizes them with iterative preference alignment. MiniOneRec (Kong et al., 2025) provides an open-source implementation using Qwen2.5-0.5B as its backbone. It adds semantic IDs to the vocabulary as new tokens, jointly trains history-to-SID, title-to-SID, SID-to-title, and history-to-target-title tasks during supervised fine-tuning (SFT), and then uses GRPO to further optimize recommendation. Our MiniOneRec experiments use the upstream semantic IDs with a shared procedure for handling item collisions.

The upstream [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) project provides the dataset, semantic ID codebook, and SFT + GRPO recipe. This repository adds shared data loading and evaluation, SID collision handling, reimplementations of SASRec and TIGER based on their papers, trie-constrained decoding, layer-freezing and LoRA configurations, model-width sweeps, training and inference cost measurements, and scripts to reproduce runs and rebuild all figures offline from the snapshot.

We use a time-windowed subset of Amazon Reviews 2023's `Industrial_and_Scientific` category, with the split and SID codebook taken from a pinned MiniOneRec revision. The original catalog has 3,686 items, reduced to 3,675 after SID collision handling. There are 36,259 training targets, 4,532 validation examples, and 4,533 test examples from 1,987 users. User histories are capped at 10 items.

## Key findings

![Test Recall and NDCG for the four configurations](figures/fig1_main_results.svg)

- **Full-parameter MiniOneRec achieves the best ranking quality after GRPO; SFT alone is comparable to SASRec.** Test NDCG@10 is 0.1061 for SFT alone, 0.1080 for SASRec d256, and 0.1131 after GRPO. In paired comparisons bootstrapped by user, SFT + RL improves by 0.0071 over SFT (95% bootstrap interval: [0.0032, 0.0109]) and by 0.0051 over SASRec ([0.0005, 0.0097]). TIGER d128 scores 0.0964.
- **Gains come from mid-popularity and long-tail items; head items decline slightly.** Compared with SASRec, SFT + RL yields 35 more top-10 hits on long-tail items and 9 more on mid-popularity items, but 37 fewer on head items (see [Question 1](#question-1-where-do-the-gains-come-from)).
- **GRPO gains depend on which parameters are trainable.** Full fine-tuning and training the last 12 layers show clear gains; training the last 4 layers or low-rank adapters does not (see [Question 3](#question-3-which-configurations-benefit-from-rl)).
- **The ranking improvement comes at a high compute cost.** Compared with SASRec, MiniOneRec has about 196× as many parameters, uses about 5,900× as many cumulative training GPU-hours, and has about 93× the median single-request latency, for a gain of 0.0051 in test NDCG@10.

| Configuration | Parameters | Validation NDCG@10 | Test Recall@10 | Test NDCG@10 | User-macro NDCG@10 | Cumulative training GPU-hours |
|---|---:|---:|---:|---:|---:|---:|
| SASRec d256 | 2.52 M | 0.1169 | 0.1496 | 0.1080 | 0.0707 | 0.00101 |
| TIGER d128 | 1.93 M | 0.1031 | 0.1383 | 0.0964 | 0.0620 | 0.01840 |
| MiniOneRec SFT | 494.29 M | 0.1164 | 0.1482 | 0.1061 | 0.0680 | 1.89355 |
| MiniOneRec SFT + RL | 494.29 M | 0.1213 | 0.1518 | 0.1131 | 0.0731 | 5.91461 |

Configurations are selected by validation NDCG@10. We first pick a checkpoint for each run, then select one of four widths for SASRec and TIGER, respectively. [Width sweeps](results/capacity.md) · [All 23 runs](results/summary.md) · [Paired comparison intervals](results/paired.json)

### Compute cost and inference latency

![Parameter counts and cumulative training GPU-hours](figures/fig7_compute.svg)

Training GPU-hours are calculated as training-loop wall time multiplied by the number of GPUs, excluding validation, final evaluation, and benchmarking. SASRec, TIGER, and SFT each use one GPU; RL uses eight. Upstream pretraining and codebook generation are not counted.

| Configuration | Single-request P50 / P95 (ms) | Latency measurements | Throughput batch size | Examples/s |
|---|---:|---:|---:|---:|
| SASRec d256 | 2.40 / 2.42 | 200 | 256 | 98,186.3 |
| TIGER d128 | 42.72 / 42.96 | 50 | 256 | 3,561.9 |
| MiniOneRec SFT | 213.05 / 215.06 | 20 | 64 | 123.9 |
| MiniOneRec SFT + RL | 222.89 / 223.47 | 20 | 64 | 121.9 |

Inference benchmarks were run offline on one GPU. They include input construction and returning the top 20 predictions, but exclude network and serving queue time. Batch sizes, request pools, and measurement counts differ across models, so these numbers do not compare throughput at a fixed batch size. MiniOneRec's P95 is based on only 20 measurements.

## Research questions and analysis

### Question 1: Where do the gains come from?

![Results by target popularity, history length, and whether the user appears in training](figures/fig4_strata.svg)

| Test NDCG@10 | Head | Mid-popularity | Long tail | New items | Cold users | Warm users |
|---|---:|---:|---:|---:|---:|---:|
| Examples | 1,847 | 874 | 1,665 | 147 | 1,815 | 2,718 |
| SASRec d256 | 0.2267 | 0.0529 | 0.0149 | 0 | 0.1551 | 0.0766 |
| TIGER d128 | 0.2116 | 0.0378 | 0.0079 | 0 | 0.1450 | 0.0640 |
| MiniOneRec SFT | 0.2204 | 0.0514 | 0.0172 | 0.0024 | 0.1512 | 0.0759 |
| MiniOneRec SFT + RL | 0.2235 | 0.0650 | 0.0247 | 0.0145 | 0.1630 | 0.0798 |

**Gains are concentrated in the long tail and mid-popularity groups, with a slight decline on head items.** Compared with SASRec, SFT + RL raises test NDCG@10 from 0.0149 to 0.0247 in the long tail (about a 66% relative increase) and from 0.0529 to 0.0650 in the mid-popularity group, while dropping from 0.2267 to 0.2235 on head items. It adds 35 top-10 hits in the long tail, 9 on mid-popularity items, and 3 on new items, while losing 37 on head items. Total hits rise from 678 to 688. The generative model's advantage is not better ranking on head items, but more hits in groups where the conventional model scores poorly.

### Question 2: Does MiniOneRec do better because it has more parameters?

![Model width versus validation and test NDCG](figures/fig5_capacity_law.svg)

![Validation curves by model width](figures/fig6_capacity_curves.svg)

**Widening did not consistently improve performance within the tested range, and it did not close the gap to MiniOneRec.** SASRec's validation NDCG@10 peaks at 0.1169 when widened from d64 to d256 (2.52 M parameters). At d512 (8.19 M), validation NDCG@10 drops to 0.1152 and test NDCG@10 drops from 0.1080 to 0.1028. For TIGER, validation NDCG@10 falls monotonically from 0.1031 at d128 (1.93 M) to 0.1002 at d384 (16.8 M). Wider configurations also reach their validation peaks earlier (epoch 29 to 6 for SASRec and 27 to 11 for TIGER). The best wider SASRec variant (0.1080) still trails MiniOneRec SFT + RL (0.1131), so widening SASRec alone did not match MiniOneRec's gain in this sweep.

### Question 3: Which configurations benefit from RL?

![Share of trainable parameters and the change after RL](figures/fig2_capacity.svg)

| Trainable parameters for SFT and RL | Share | SFT NDCG@10 | SFT + RL NDCG@10 | Change | Best step on validation |
|---|---:|---:|---:|---:|---:|
| LoRA r8 q/v + SID | 0.21% | 0.1029 | 0.1029 | 0 | 0 |
| LoRA r32 qkvo + SID | 0.97% | 0.1033 | 0.1042 | +0.0009 | 2,268 |
| Last 4 layers + SID | 12.17% | 0.1022 | 0.1022 | 0 | 0 |
| Last 12 layers + SID | 36.31% | 0.1073 | 0.1121 | +0.0048 | 2,268 |
| Full fine-tuning | 100% | 0.1061 | 0.1131 | +0.0071 | 2,268 |

**Among the tested configurations, clear GRPO gains appear only when at least about 36% of the parameters are trainable.** Training the last 12 layers (36.31%) or all parameters (100%) raises test NDCG@10 by 0.0048 or 0.0071, respectively. Both select the step-2,268 checkpoint on validation. LoRA r8 (0.21%) and the last 4 layers (12.17%) select step 0, reverting to the SFT checkpoint, with no gain. LoRA r32 (0.97%) gains only 0.0009. Thus, training only adapters or a few layers did not produce comparable RL gains in these runs. The last 12 layers scored 0.1230 on validation, above full fine-tuning's 0.1213, but the main table reports the fixed full-parameter configuration. Changes use unrounded scores. For RL, the checkpoint is selected by validation score from steps 0, 1,134, and 2,268; step 0 denotes the SFT starting checkpoint.

![Validation results at the three evaluation checkpoints](figures/fig3_rl_curves.svg)

![Group hit rate and KL, smoothed over 20 logged points](figures/fig8_rl_dynamics.svg)

In the training logs, `hit@16` is the fraction of 16-candidate groups that contain the target, with distinct candidates in each group. Over 227 logged points, it averages 0.9409 for the last-4-layer configuration and 0.4451 for full fine-tuning, matching the fraction of groups with nonzero advantages. A high group hit rate by itself does not establish training saturation, vanishing advantages, or KL-dominated updates.

## Reproduction

### Quick start (CPU)

Run the following from the repository root with Python 3.11. The example takes about three minutes.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
python -m pip install -r requirements/cpu.txt
python scripts/prepare_data.py
python scripts/reproduce.py r5k_sasrec_s42 --device cpu
python scripts/collect_results.py --runs_dir runs
```

The preparation script retrieves the five required files if missing from a pinned upstream revision, verifies their SHA-256 checksums, and exports the codebook. Add `--offline` if you already have the inputs. See the [third-party notices](THIRD_PARTY_NOTICES.md) before downloading. The example uses d64, not the d256 configuration in the main table. In one four-thread CPU run with PyTorch 2.5.1+cpu, training took about 206 seconds, the best checkpoint was at epoch 33, and test Recall@10 and NDCG@10 were 0.1427 and 0.1026. Results and runtime depend on the environment. The run directory contains `best.pt`, `test_topk.npy`, `results.json`, and `log.jsonl`. The summary is written to `runs/report/summary.md`.

### Rebuild the results and eight figures offline

This requires only the [sanitized experiment snapshot](results/snapshot/), not training data, weights, or PyTorch.

```bash
python -m pip install -r requirements/plots.txt
python scripts/collect_results.py
python scripts/collect_capacity.py
python scripts/make_figures.py
```

These commands generate [summary.csv](results/summary.csv), [summary.md](results/summary.md), [capacity.md](results/capacity.md), and eight SVG figures. To summarize new runs, use `python scripts/collect_results.py --runs_dir runs`. The script automatically discovers results in direct subdirectories. If no valid records are found, it exits without overwriting the existing summary.

### Train the configurations in the main table

In a separate Python 3.11 virtual environment, install the appropriate accelerated build of PyTorch 2.5.1 for your machine before installing the remaining dependencies. Prepare the [Qwen2.5-0.5B base weights and tokenizer](https://huggingface.co/Qwen/Qwen2.5-0.5B) before training MiniOneRec. SASRec and TIGER do not require Qwen.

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

`reproduce.py --help` lists all configurations. Add `--dry-run` after a run name to preview the command. The original RL run used eight GPUs, a global batch of 32 prompts per step, and a group size of 16. Use `--rl-cards 1` to run on one GPU, noting that runtime, peak GPU memory, and the training trajectory may differ. The logged peak GPU memory was about 36.8 GiB for full-parameter SFT and 16.6 GiB for the main RL process.

### Run local tests

```bash
python -m pip install -r requirements/test.txt
cd code
python -m unittest tests.test_semid tests.test_sasrec tests.test_tiger tests.test_reproduction
python -m unittest tests.test_minionerec
python -m unittest tests.test_minionerec_rl
```

Tests that load model weights require the full dependencies and `QWEN_DIR` and are skipped if not configured. Run the two MiniOneRec test modules separately and allow about 20 GiB of memory.

### Repository layout

- [code/](code/): data loading and shared evaluation (`recbench/`), SASRec (`sasrec/`), TIGER and trie decoding (`tiger/`), MiniOneRec SFT/GRPO (`minionerec/`), standalone RQ-VAE experiments (`semid/`), and unit tests (`tests/`).
- [scripts/](scripts/): data preparation, training reproduction, result aggregation, prediction checks, and plotting.
- [configs/](configs/): pinned upstream revisions and SHA-256 manifests.
- [results/](results/): experiment records and summaries. Figures are in [figures/](figures/).
- `data/official/` and `artifacts/semid_official/` are generated locally by the data preparation script and are not included in the repository.

## Sources and citations

This repository uses the dataset, semantic ID codebook, and training recipe (SFT + GRPO) released by [MiniOneRec](https://github.com/AkaliKong/MiniOneRec). It extends that work by evaluating SASRec and TIGER under the same protocol, adding model-width sweeps, and analyzing results by subgroup. We reimplemented all three models from their papers rather than copying the reference implementations.

If you find these results useful, please cite the upstream work first:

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

@inproceedings{hidasi2016gru4rec,
  title     = {Session-based Recommendations with Recurrent Neural Networks},
  author    = {Hidasi, Bal{\'a}zs and Karatzoglou, Alexandros and Baltrunas, Linas and Tamm, Domonkos},
  booktitle = {ICLR},
  year      = {2016}
}

@inproceedings{lee2022rqvae,
  title     = {Autoregressive Image Generation using Residual Quantization},
  author    = {Lee, Doyup and Kim, Chiheon and Kim, Saehoon and Cho, Minsu and Han, Wook-Shin},
  booktitle = {CVPR},
  year      = {2022}
}

@inproceedings{zheng2024lcrec,
  title     = {Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation},
  author    = {Zheng, Bowen and Hou, Yupeng and Lu, Hongyu and Chen, Yu and Zhao, Wayne Xin and Chen, Ming and Wen, Ji-Rong},
  booktitle = {ICDE},
  year      = {2024}
}

@inproceedings{geng2022p5,
  title     = {Recommendation as Language Processing (RLP): A Unified Pretrain, Personalized Prompt \& Predict Paradigm (P5)},
  author    = {Geng, Shijie and Liu, Shuchang and Fu, Zuohui and Ge, Yingqiang and Zhang, Yongfeng},
  booktitle = {RecSys},
  year      = {2022}
}

@article{deng2025onerec,
  title  = {OneRec: Unifying Retrieve and Rank with Generative Recommender and Iterative Preference Alignment},
  author = {Deng, Jiaxin and Wang, Shiyao and Cai, Kuo and Ren, Lejian and Hu, Qigen and Ding, Weifeng and Luo, Qiang and Zhou, Guorui},
  year   = {2025},
  eprint = {2502.18965},
  archivePrefix = {arXiv}
}
```

See the [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licenses for the data, upstream semantic IDs, embeddings, and model weights. The code in this repository is released under the [MIT License](LICENSE).

## Additional notes

### Paired bootstrap intervals

The [prediction-checking script](scripts/check_predictions.py) reads each run's `test_topk.npy` in the original test order and checks overall, user-macro, and subgroup metrics, as well as validity and duplicate rates. For each fixed model pair, it computes a difference for each example, then aggregates the differences and counts by user. Each bootstrap replicate samples 1,987 users with replacement, keeps all records for each sampled user, and divides the sum of the differences by the total example count. We use seed 42 and 10,000 replicates, taking the 2.5th and 97.5th percentiles. The saved intervals are not adjusted for multiple comparisons and do not capture uncertainty from retraining. Prediction files are not distributed in the public snapshot, so the summary CSV alone is insufficient to reconstruct within-user paired differences. If you have the prediction files, run:

```bash
python scripts/check_predictions.py --runs_dir runs --out runs/paired.json
```

### Experiment snapshot and cost measurements

The [snapshot](results/snapshot/) contains configurations and aggregate results for the original 23 single-seed runs. Each directory includes `results.json` and an abridged `log.jsonl` retaining validation curves, logged steps, group hit rates, fractions of groups with nonzero advantages, hit ranks, and KL. Hostnames, absolute paths, and weights have been removed. The original training used a CUDA-compatible build of PyTorch 2.5.1, and the SFT logs record transformers 4.57.1. The current requirements use accelerate 1.10.1, which is compatible with PyTorch 2.5.1. For eight-GPU RL, the global step count per epoch is 36,259 / 32 rounded up, or 1,134 steps; two epochs total 2,268 steps. Training group size (16) and evaluation beam width (20) are configured separately.

The [benchmark code](code/recbench/cost.py) runs 20 warm-up iterations per batch size. It reports P50 and P95 latency at batch size 1 and computes batched throughput by dividing the actual batch size by median elapsed time. SASRec and TIGER sample requests from all test histories; MiniOneRec samples from the first 512 examples. For RL, only the main process runs the benchmark. Warm-up, final evaluation, checkpoint writing, and benchmarking are excluded from training GPU-hours; RL candidate generation is included.

### SID collision handling

The upstream codebook contains 15 groups with collisions among three-token SIDs. We compare titles only within collision groups. In 11 groups, items share the same title and are merged, keeping the item with the smallest ID. The other 4 groups contain 9 items, which receive a fourth token to distinguish them. We do not merge globally by title because scraped data issues and differences in specifications can produce identical titles. The final catalog contains 3,675 items and 563 valid tokens, with ID 0 reserved for padding. Merging raises the number of test examples whose target equals the last item in the history from 122 to 197. These examples are retained in the main evaluation. See `resolve_collisions` in [official.py](code/recbench/official.py). The main table uses the upstream codebook. The standalone RQ-VAE experiment uses upstream item embeddings; the following smoke test trains on only the first 500 representative items to check that the data and algorithm work together. Keep its output directory separate from the codebook used in the main table:

```bash
python scripts/prepare_data.py --with-embeddings
cd code
python -m semid.build --data_dir ../data --out ../runs/rq_smoke \
    --limit 500 --epochs 2 --eval_every 1 --device cpu
```
