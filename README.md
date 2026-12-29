# 生成式推荐比传统推荐更好吗？——SASRec、TIGER 与 MiniOneRec 的统一评测

<details>
<summary><strong>English</strong></summary>

## Is Generative Recommendation Better Than Traditional Recommendation? A Unified Evaluation of SASRec, TIGER, and MiniOneRec

Generative recommendation reframes next-item prediction as the generation of semantic IDs or text. Two approaches have emerged: semantic ID generation, exemplified by TIGER, and generation with pretrained language models, exemplified by OneRec and MiniOneRec. Using the same catalog of 3,675 items, the same chronological split, and the same evaluator, we compare SASRec, a conventional item-ID scoring model, with a representative of each generative approach. We ask three questions: Where do the gains come from? Can a wider SASRec match MiniOneRec, or does increasing parameter count alone fall short? And how well does the pretrained language model perform when different subsets of its parameters are fine-tuned? The data come from the `Industrial_and_Scientific` subset of Amazon Reviews 2023.

### Background

**The conventional approach: scoring item IDs.** Most sequential recommenders treat each item as a vocabulary entry, learn an embedding for it, and score items across the vocabulary. GRU4Rec (Hidasi et al., 2016) uses an RNN to model sessions; SASRec (Kang & McAuley, 2018) uses causal self-attention to predict the next item. SASRec is inexpensive to train and run, but its item representations come only from interactions. It therefore struggles to learn representations for sparse long-tail and cold-start items and cannot use item text or pretrained language knowledge. Generative recommenders instead generate item identifiers token by token, making it possible to incorporate text semantics and pretrained knowledge.

- **Approach 1: semantic ID generation (TIGER and related models).** TIGER (Rajput et al., 2023) trains an RQ-VAE (Lee et al., 2022) on item text embeddings, quantizing each item into a tuple of codewords (e.g., `<a_12><b_45><c_7>`). An encoder–decoder then generates the target item's semantic ID (SID). Similar items can share prefix codewords, and trie-constrained decoding ensures that only valid catalog items are generated. LC-Rec (Zheng et al., 2024) further combines semantic IDs with language models.
- **Approach 2: generation with language models (P5, OneRec, MiniOneRec, and related models).** P5 (Geng et al., 2022) casts multiple recommendation tasks as text-to-text generation. OneRec (Deng et al., 2025) unifies generative retrieval and ranking and optimizes them with iterative preference alignment. MiniOneRec (Kong et al., 2025) provides an open-source implementation using Qwen2.5-0.5B as its backbone. It adds semantic IDs to the vocabulary as new tokens, jointly trains history-to-SID, title-to-SID, SID-to-title, and history-to-target-title tasks during supervised fine-tuning (SFT), and then uses GRPO to further optimize recommendation. Our MiniOneRec experiments use the upstream semantic IDs with a shared procedure for handling item collisions.

The upstream [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) project provides the dataset, semantic ID codebook, and SFT + GRPO recipe. This repository adds shared data loading and evaluation, SID collision handling, reimplementations of SASRec and TIGER based on their papers, trie-constrained decoding, layer-freezing and LoRA configurations, model-width sweeps, training and inference cost measurements, and scripts to reproduce runs and rebuild all figures offline from the snapshot.

We use a time-windowed subset of Amazon Reviews 2023's `Industrial_and_Scientific` category, with the split and SID codebook taken from a pinned MiniOneRec revision. The original catalog has 3,686 items, reduced to 3,675 after SID collision handling. There are 36,259 training targets, 4,532 validation examples, and 4,533 test examples from 1,987 users. User histories are capped at 10 items.

### Key findings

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

#### Compute cost and inference latency

![Parameter counts and cumulative training GPU-hours](figures/fig7_compute.svg)

Training GPU-hours are calculated as training-loop wall time multiplied by the number of GPUs, excluding validation, final evaluation, and benchmarking. SASRec, TIGER, and SFT each use one GPU; RL uses eight. Upstream pretraining and codebook generation are not counted.

| Configuration | Single-request P50 / P95 (ms) | Latency measurements | Throughput batch size | Examples/s |
|---|---:|---:|---:|---:|
| SASRec d256 | 2.40 / 2.42 | 200 | 256 | 98,186.3 |
| TIGER d128 | 42.72 / 42.96 | 50 | 256 | 3,561.9 |
| MiniOneRec SFT | 213.05 / 215.06 | 20 | 64 | 123.9 |
| MiniOneRec SFT + RL | 222.89 / 223.47 | 20 | 64 | 121.9 |

Inference benchmarks were run offline on one GPU. They include input construction and returning the top 20 predictions, but exclude network and serving queue time. Batch sizes, request pools, and measurement counts differ across models, so these numbers do not compare throughput at a fixed batch size. MiniOneRec's P95 is based on only 20 measurements.

### Research questions and analysis

#### Question 1: Where do the gains come from?

![Results by target popularity, history length, and whether the user appears in training](figures/fig4_strata.svg)

| Test NDCG@10 | Head | Mid-popularity | Long tail | New items | Cold users | Warm users |
|---|---:|---:|---:|---:|---:|---:|
| Examples | 1,847 | 874 | 1,665 | 147 | 1,815 | 2,718 |
| SASRec d256 | 0.2267 | 0.0529 | 0.0149 | 0 | 0.1551 | 0.0766 |
| TIGER d128 | 0.2116 | 0.0378 | 0.0079 | 0 | 0.1450 | 0.0640 |
| MiniOneRec SFT | 0.2204 | 0.0514 | 0.0172 | 0.0024 | 0.1512 | 0.0759 |
| MiniOneRec SFT + RL | 0.2235 | 0.0650 | 0.0247 | 0.0145 | 0.1630 | 0.0798 |

**Gains are concentrated in the long tail and mid-popularity groups, with a slight decline on head items.** Compared with SASRec, SFT + RL raises test NDCG@10 from 0.0149 to 0.0247 in the long tail (about a 66% relative increase) and from 0.0529 to 0.0650 in the mid-popularity group, while dropping from 0.2267 to 0.2235 on head items. It adds 35 top-10 hits in the long tail, 9 on mid-popularity items, and 3 on new items, while losing 37 on head items. Total hits rise from 678 to 688. The generative model's advantage is not better ranking on head items, but more hits in groups where the conventional model scores poorly.

#### Question 2: Does MiniOneRec do better because it has more parameters?

![Model width versus validation and test NDCG](figures/fig5_capacity_law.svg)

![Validation curves by model width](figures/fig6_capacity_curves.svg)

**Widening did not consistently improve performance within the tested range, and it did not close the gap to MiniOneRec.** SASRec's validation NDCG@10 peaks at 0.1169 when widened from d64 to d256 (2.52 M parameters). At d512 (8.19 M), validation NDCG@10 drops to 0.1152 and test NDCG@10 drops from 0.1080 to 0.1028. For TIGER, validation NDCG@10 falls monotonically from 0.1031 at d128 (1.93 M) to 0.1002 at d384 (16.8 M). Wider configurations also reach their validation peaks earlier (epoch 29 to 6 for SASRec and 27 to 11 for TIGER). The best wider SASRec variant (0.1080) still trails MiniOneRec SFT + RL (0.1131), so widening SASRec alone did not match MiniOneRec's gain in this sweep.

#### Question 3: Which configurations benefit from RL?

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

### Reproduction

#### Quick start (CPU)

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

#### Rebuild the results and eight figures offline

This requires only the [sanitized experiment snapshot](results/snapshot/), not training data, weights, or PyTorch.

```bash
python -m pip install -r requirements/plots.txt
python scripts/collect_results.py
python scripts/collect_capacity.py
python scripts/make_figures.py
```

These commands generate [summary.csv](results/summary.csv), [summary.md](results/summary.md), [capacity.md](results/capacity.md), and eight SVG figures. To summarize new runs, use `python scripts/collect_results.py --runs_dir runs`. The script automatically discovers results in direct subdirectories. If no valid records are found, it exits without overwriting the existing summary.

#### Train the configurations in the main table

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

#### Run local tests

```bash
python -m pip install -r requirements/test.txt
cd code
python -m unittest tests.test_semid tests.test_sasrec tests.test_tiger tests.test_reproduction
python -m unittest tests.test_minionerec
python -m unittest tests.test_minionerec_rl
```

Tests that load model weights require the full dependencies and `QWEN_DIR` and are skipped if not configured. Run the two MiniOneRec test modules separately and allow about 20 GiB of memory.

#### Repository layout

- [code/](code/): data loading and shared evaluation (`recbench/`), SASRec (`sasrec/`), TIGER and trie decoding (`tiger/`), MiniOneRec SFT/GRPO (`minionerec/`), standalone RQ-VAE experiments (`semid/`), and unit tests (`tests/`).
- [scripts/](scripts/): data preparation, training reproduction, result aggregation, prediction checks, and plotting.
- [configs/](configs/): pinned upstream revisions and SHA-256 manifests.
- [results/](results/): experiment records and summaries. Figures are in [figures/](figures/).
- `data/official/` and `artifacts/semid_official/` are generated locally by the data preparation script and are not included in the repository.

### Sources and citations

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

### Additional notes

#### Paired bootstrap intervals

The [prediction-checking script](scripts/check_predictions.py) reads each run's `test_topk.npy` in the original test order and checks overall, user-macro, and subgroup metrics, as well as validity and duplicate rates. For each fixed model pair, it computes a difference for each example, then aggregates the differences and counts by user. Each bootstrap replicate samples 1,987 users with replacement, keeps all records for each sampled user, and divides the sum of the differences by the total example count. We use seed 42 and 10,000 replicates, taking the 2.5th and 97.5th percentiles. The saved intervals are not adjusted for multiple comparisons and do not capture uncertainty from retraining. Prediction files are not distributed in the public snapshot, so the summary CSV alone is insufficient to reconstruct within-user paired differences. If you have the prediction files, run:

```bash
python scripts/check_predictions.py --runs_dir runs --out runs/paired.json
```

#### Experiment snapshot and cost measurements

The [snapshot](results/snapshot/) contains configurations and aggregate results for the original 23 single-seed runs. Each directory includes `results.json` and an abridged `log.jsonl` retaining validation curves, logged steps, group hit rates, fractions of groups with nonzero advantages, hit ranks, and KL. Hostnames, absolute paths, and weights have been removed. The original training used a CUDA-compatible build of PyTorch 2.5.1, and the SFT logs record transformers 4.57.1. The current requirements use accelerate 1.10.1, which is compatible with PyTorch 2.5.1. For eight-GPU RL, the global step count per epoch is 36,259 / 32 rounded up, or 1,134 steps; two epochs total 2,268 steps. Training group size (16) and evaluation beam width (20) are configured separately.

The [benchmark code](code/recbench/cost.py) runs 20 warm-up iterations per batch size. It reports P50 and P95 latency at batch size 1 and computes batched throughput by dividing the actual batch size by median elapsed time. SASRec and TIGER sample requests from all test histories; MiniOneRec samples from the first 512 examples. For RL, only the main process runs the benchmark. Warm-up, final evaluation, checkpoint writing, and benchmarking are excluded from training GPU-hours; RL candidate generation is included.

#### SID collision handling

The upstream codebook contains 15 groups with collisions among three-token SIDs. We compare titles only within collision groups. In 11 groups, items share the same title and are merged, keeping the item with the smallest ID. The other 4 groups contain 9 items, which receive a fourth token to distinguish them. We do not merge globally by title because scraped data issues and differences in specifications can produce identical titles. The final catalog contains 3,675 items and 563 valid tokens, with ID 0 reserved for padding. Merging raises the number of test examples whose target equals the last item in the history from 122 to 197. These examples are retained in the main evaluation. See `resolve_collisions` in [official.py](code/recbench/official.py). The main table uses the upstream codebook. The standalone RQ-VAE experiment uses upstream item embeddings; the following smoke test trains on only the first 500 representative items to check that the data and algorithm work together. Keep its output directory separate from the codebook used in the main table:

```bash
python scripts/prepare_data.py --with-embeddings
cd code
python -m semid.build --data_dir ../data --out ../runs/rq_smoke \
    --limit 500 --epochs 2 --eval_every 1 --device cpu
```

</details>

生成式推荐把「预测下一个商品」改写为生成语义 ID 或文本，近年形成了两条路线：以 TIGER 为代表的语义 ID 生成，和以 OneRec、MiniOneRec 为代表、直接借助预训练语言模型的生成。本项目在同一个商品目录（3,675 件商品）、同一时间切分和同一评测器下，比较传统 ID 打分的 SASRec 与两条路线的代表模型，回答三个问题：增益出现在哪些样本上、MiniOneRec 的优势是否来自更多参数（把 SASRec 加宽能否同样受益），以及不同微调范围下预训练语言模型是否仍可以保持较好的效果。数据来自 Amazon Reviews 2023 的 `Industrial_and_Scientific` 子集。

## 背景

**传统范式：ID 打分。** 主流序列推荐把商品当作词表中的一个 ID，为每件商品学习嵌入并在词表上输出打分分布。GRU4Rec（Hidasi et al., 2016）用 RNN 建模会话；SASRec（Kang & McAuley, 2018）改用因果自注意力预测下一个商品，训练和推理便宜，但商品表示只能从交互数据学习，交互稀疏的长尾和冷启动商品难以学好，模型也无法利用商品文本中的语义与语言知识。生成式推荐由此提出：把目标从「在词表上打分」改为「逐个生成商品标识」，让文本语义和预训练知识进入推荐。

- **生成式路径一：语义 ID 生成（TIGER 等）。** TIGER（Rajput et al., 2023）先用商品文本 embedding 训练 RQ-VAE（Lee et al., 2022），把每件商品逐层量化为若干码字组成的元组（如 `<a_12><b_45><c_7>`），再用编码器-解码器生成目标商品的语义 ID。语义相近的商品共享前缀码字，解码可用前缀树约束，保证只生成合法商品。LC-Rec（Zheng et al., 2024）进一步把语义 ID 与语言模型结合。
- **生成式路径二：借助语言模型的生成（P5、OneRec、MiniOneRec 等）。** P5（Geng et al., 2022）把多种推荐任务统一成文本到文本的生成；OneRec（Deng et al., 2025）将生成式检索与排序统一，并用迭代偏好对齐优化；MiniOneRec（Kong et al., 2025）提供开源实现，以 Qwen2.5-0.5B 为骨干，把语义 ID 作为新 token 加入词表，在 SFT 中联合训练「历史→SID」「标题→SID」「SID→标题」「历史→目标标题」，再用 GRPO 继续优化推荐任务。本实验比较的 MiniOneRec 属于这条路线，使用上游提供的语义 ID，并对冲突商品做统一处理。

上游 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 提供数据集、语义 ID 码本和 SFT + GRPO 训练配方。本项目在此之上实现统一的数据加载与评测器、SID 冲突处理、按论文重实现的 SASRec 与 TIGER、前缀树约束解码、层冻结与 LoRA 两种可训练范围、容量扫描、训练与推理成本测量，以及从快照重放运行并离线重建全部图表的脚本。

数据为 Amazon Reviews 2023 的 `Industrial_and_Scientific` 时间窗子集，切分与语义 ID 码本取自 MiniOneRec 的固定版本。目录原有 3,686 件商品，经 SID 冲突处理后为 3,675 件；训练 36,259 个预测目标，验证 4,532 条，测试 4,533 条（1,987 名用户），历史长度上限为 10。

## 主要结论

![四项配置在测试集上的 Recall 和 NDCG](figures/fig1_main_results.svg)

- **全参数 MiniOneRec 加 GRPO 后排序质量最高，单独 SFT 与 SASRec 持平。** SFT 的 test NDCG@10 为 0.1061，SASRec d256 为 0.1080；加入 GRPO 后为 0.1131。按用户配对比较，SFT + RL 相对 SFT 增加 0.0071，95% bootstrap 区间 [0.0032, 0.0109]；相对 SASRec 增加 0.0051，区间 [0.0005, 0.0097]。TIGER d128 为 0.0964。
- **增益来自腰部和长尾商品，头部商品略有下降。** 相对 SASRec，SFT + RL 的 Top-10 命中在长尾增加 35 条、腰部增加 9 条，头部减少 37 条（见[问题 1](#问题-1增益出现在哪些样本上)）。
- **GRPO 收益取决于可训练范围。** 全参数和末 12 层有正收益，末 4 层和低秩适配器没有（见[问题 3](#问题-3在哪些配置上观察到-rl-收益)）。
- **质量提升的代价很高。** MiniOneRec 的参数量约为 SASRec 的 196 倍，累计训练卡时约为 5,900 倍，单请求 P50 延迟约为 93 倍，换来的是 test NDCG@10 相对 SASRec 增加 0.0051。

| 配置 | 参数量 | valid NDCG@10 | test Recall@10 | test NDCG@10 | 用户等权 NDCG@10 | 累计训练卡时 |
|---|---:|---:|---:|---:|---:|---:|
| SASRec d256 | 2.52 M | 0.1169 | 0.1496 | 0.1080 | 0.0707 | 0.00101 |
| TIGER d128 | 1.93 M | 0.1031 | 0.1383 | 0.0964 | 0.0620 | 0.01840 |
| MiniOneRec SFT | 494.29 M | 0.1164 | 0.1482 | 0.1061 | 0.0680 | 1.89355 |
| MiniOneRec SFT + RL | 494.29 M | 0.1213 | 0.1518 | 0.1131 | 0.0731 | 5.91461 |

配置按验证集 NDCG@10 选择：每次运行先选检查点，SASRec 和 TIGER 再从四个宽度中选一个。[宽度扫描](results/capacity.md) · [全部 23 次运行](results/summary.md) · [区间数据](results/paired.json)

### 成本与推理延迟

![参数量和累计训练卡时](figures/fig7_compute.svg)

训练卡时为训练循环用时乘参与卡数，不含验证、最终评测和测速；SASRec、TIGER、SFT 各用一张卡，RL 用八张卡，训练时间不含上游预训练和码本生成。

| 配置 | 单请求 P50 / P95（ms） | 延迟测量次数 | 吞吐测试批量 | 样本/秒 |
|---|---:|---:|---:|---:|
| SASRec d256 | 2.40 / 2.42 | 200 | 256 | 98,186.3 |
| TIGER d128 | 42.72 / 42.96 | 50 | 256 | 3,561.9 |
| MiniOneRec SFT | 213.05 / 215.06 | 20 | 64 | 123.9 |
| MiniOneRec SFT + RL | 222.89 / 223.47 | 20 | 64 | 121.9 |

测速为单卡离线测量，含输入构造和 Top-20 回传，未计网络及服务排队。模型间的批量、抽样池和测量次数不同，吞吐量不可直接作同批量对比；MiniOneRec 的 P95 仅基于 20 次测量。

## 问题与分析

### 问题 1：增益出现在哪些样本上？

![按目标热度、历史长度和训练阶段是否见过用户分组](figures/fig4_strata.svg)

| test NDCG@10 | 头部 | 腰部 | 长尾 | 新商品 | 冷用户 | 暖用户 |
|---|---:|---:|---:|---:|---:|---:|
| 样本量 | 1,847 | 874 | 1,665 | 147 | 1,815 | 2,718 |
| SASRec d256 | 0.2267 | 0.0529 | 0.0149 | 0 | 0.1551 | 0.0766 |
| TIGER d128 | 0.2116 | 0.0378 | 0.0079 | 0 | 0.1450 | 0.0640 |
| MiniOneRec SFT | 0.2204 | 0.0514 | 0.0172 | 0.0024 | 0.1512 | 0.0759 |
| MiniOneRec SFT + RL | 0.2235 | 0.0650 | 0.0247 | 0.0145 | 0.1630 | 0.0798 |

**收益集中在长尾和腰部，头部略有下降。** 相对 SASRec，SFT + RL 的 test NDCG@10 在长尾组从 0.0149 升至 0.0247（相对提升约 66%），在腰部从 0.0529 升至 0.0650，在头部从 0.2267 降至 0.2235。按 Top-10 命中计，长尾多命中 35 条、腰部多命中 9 条、新商品多命中 3 条，头部少命中 37 条，全体从 678 条增至 688 条。也就是说，生成式模型的优势不在于头部排序更准，而在于能把更多命中放到传统模型得分很低的商品上。

### 问题 2：MiniOneRec 的效果更好，是因为参数更多吗？

![宽度和验证集、测试集 NDCG 的关系](figures/fig5_capacity_law.svg)

![各宽度的验证集曲线](figures/fig6_capacity_curves.svg)

**在当前扫描范围内，加宽没有带来持续收益，参数量不足以解释 MiniOneRec 的优势。** SASRec 从 d64 加宽到 d256（2.52 M）时验证 NDCG@10 达到最高的 0.1169，继续加宽到 d512（8.19 M）反而回落到 0.1152，测试分从 0.1080 降到 0.1028；TIGER 从 d128（1.93 M）到 d384（16.8 M），验证分由 0.1031 单调降到 0.1002。较宽配置也更早到达验证峰值（SASRec 由第 29 轮提前到第 6 轮，TIGER 由第 27 轮提前到第 11 轮）。加宽后的最佳 SASRec（0.1080）仍低于 MiniOneRec SFT+RL（0.1131），说明单靠把 SASRec 做大追不上 MiniOneRec 的收益。

### 问题 3：在哪些配置上观察到 RL 收益？

![可训练参数占比与加入 RL 前后的变化](figures/fig2_capacity.svg)

| SFT 与 RL 的可训练范围 | 占比 | SFT NDCG@10 | SFT + RL NDCG@10 | 差值 | 验证最优步 |
|---|---:|---:|---:|---:|---:|
| LoRA r8 q/v + SID | 0.21% | 0.1029 | 0.1029 | 0 | 0 |
| LoRA r32 qkvo + SID | 0.97% | 0.1033 | 0.1042 | +0.0009 | 2,268 |
| 末 4 层 + SID | 12.17% | 0.1022 | 0.1022 | 0 | 0 |
| 末 12 层 + SID | 36.31% | 0.1073 | 0.1121 | +0.0048 | 2,268 |
| 全参数 | 100% | 0.1061 | 0.1131 | +0.0071 | 2,268 |

**GRPO 的收益随可训练范围增大而出现：只有可训练参数占比达到 36% 以上才有明显提升。** 末 12 层（36.31%）和全参数（100%）的 test NDCG@10 分别提升 0.0048 和 0.0071，均在验证集上选中第 2,268 步检查点；LoRA r8（0.21%）和末 4 层（12.17%）的最优步为 0，即回退到 SFT 起点、没有收益；LoRA r32（0.97%）仅提升 0.0009。也就是说，冻结大部分参数、只训练适配器或少数层不足以获得 RL 收益，需要足够大的可训练范围。末 12 层的验证 NDCG@10 为 0.1230，高于全参数的 0.1213，但主表仍采用全参数这条固定路线。差值由未舍入数值计算；RL 用验证集在第 0、1,134 和 2,268 步之间选择，最优步为 0 表示回退到 SFT 起点。

![训练过程中三个评测点的验证表现](figures/fig3_rl_curves.svg)

![按 20 个日志点平滑的组命中率和 KL](figures/fig8_rl_dynamics.svg)

训练日志中，`hit@16` 衡量一组 16 个互异候选包含目标的组占比。末 4 层与全参数配置在 227 个记录点的均值分别为 0.9409 和 0.4451，与非零优势组占比一致；高命中率本身不能证明训练饱和、优势消失或 KL 主导更新。



## 复现

### 快速开始（CPU）

以下命令从仓库根目录运行，使用 Python 3.11，约 3 分钟跑完。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
python -m pip install -r requirements/cpu.txt
python scripts/prepare_data.py
python scripts/reproduce.py r5k_sasrec_s42 --device cpu
python scripts/collect_results.py --runs_dir runs
```

准备脚本从固定上游版本下载缺失的 5 个文件，校验 SHA-256 并导出码本，已有输入时可加 `--offline`；获取前请阅读[第三方资源说明](THIRD_PARTY_NOTICES.md)。示例使用 d64（主表为 d256），在 CPU、四线程、PyTorch 2.5.1+cpu 的一次运行中耗时约 206 秒，最佳轮次 33，test Recall@10 为 0.1427，NDCG@10 为 0.1026，结果和时长随环境变化。运行目录包含 `best.pt`、`test_topk.npy`、`results.json` 和 `log.jsonl`，汇总见 `runs/report/summary.md`。

### 离线重建结果和八张图

只读取[脱敏实验记录](results/snapshot/)，无需训练数据、权重或 PyTorch。

```bash
python -m pip install -r requirements/plots.txt
python scripts/collect_results.py
python scripts/collect_capacity.py
python scripts/make_figures.py
```

生成 [summary.csv](results/summary.csv)、[summary.md](results/summary.md)、[capacity.md](results/capacity.md) 和八张 SVG。新训练只需运行 `python scripts/collect_results.py --runs_dir runs`，脚本自动发现任意直接子目录中的结果，缺少有效记录时退出并保留原汇总。

### 主表训练

使用单独的 Python 3.11 虚拟环境，为本机安装匹配的 PyTorch 2.5.1 加速版，再安装其余依赖。训练前准备 [Qwen2.5-0.5B 基座权重](https://huggingface.co/Qwen/Qwen2.5-0.5B)和分词器；SASRec 和 TIGER 无需 Qwen。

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

`reproduce.py --help` 列出全部配置，给运行名追加 `--dry-run` 可预览实际命令。历史 RL 使用 8 卡，全局每步 32 个 prompt，组大小 16；加 `--rl-cards 1` 可单卡运行，但运行时长、峰值显存与数值轨迹可能改变。全参数 SFT 历史峰值约 36.8 GiB，RL 主进程约 16.6 GiB。

### 本地测试

```bash
python -m pip install -r requirements/test.txt
cd code
python -m unittest tests.test_semid tests.test_sasrec tests.test_tiger tests.test_reproduction
python -m unittest tests.test_minionerec
python -m unittest tests.test_minionerec_rl
```

带权重的测试需要完整依赖和 `QWEN_DIR`，未配置时会跳过。两个 MiniOneRec 模块建议逐个执行，并预留约 20 GiB 内存。

### 仓库结构

- [code/](code/)：数据加载与统一评测器（`recbench/`）、SASRec（`sasrec/`）、TIGER 与前缀树（`tiger/`）、MiniOneRec SFT/GRPO（`minionerec/`）、独立 RQ-VAE 实验（`semid/`）及单元测试（`tests/`）。
- [scripts/](scripts/)：数据准备、训练复现、结果汇总、预测复核与绘图。
- [configs/](configs/)：上游文件版本与 SHA-256 清单。
- [results/](results/)：实验记录与汇总；图表在 [figures/](figures/)。
- `data/official/` 与 `artifacts/semid_official/` 由数据准备脚本在本地生成，不在仓库中。

## 来源与引用

本仓库使用 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 公开发布的数据集、语义 ID 码本与训练配方（SFT + GRPO），并在其基础上补做了三点：把 SASRec 与 TIGER 纳入同一评测口径、加入容量扫描、以及基于分群的结果分析。三个模型均按各自论文重新实现，未复制各论文的参考实现。

如果本仓库的结果对你有用，请优先引用上游工作：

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

数据、上游语义 ID、嵌入和模型权重的来源及许可见[第三方资源说明](THIRD_PARTY_NOTICES.md)。本项目代码采用 [MIT 许可](LICENSE)。

## 补充说明

### 配对区间

[复核脚本](scripts/check_predictions.py) 按原始测试顺序读取每次运行的 `test_topk.npy`，核对整体、用户等权、分群、有效性和重复率。对每一对固定模型，先逐条相减，再按用户分别累加差值和样本数；每轮从 1,987 名用户有放回抽取同样多的用户，保留每名用户的全部记录，以总差值除以总样本数。固定抽样随机状态为 42，重复 10,000 次，取 2.5% 和 97.5% 分位数。已保存的区间未做多重比较修正，也不衡量模型重训的不确定性。预测文件未随公开快照分发，只有汇总 CSV 时无法重算用户内的配对差值；持有预测文件时可运行：

```bash
python scripts/check_predictions.py --runs_dir runs --out runs/paired.json
```

### 实验快照与成本测量

[快照](results/snapshot/) 收录原有单种子实验的 23 份配置与汇总结果，每个目录含 `results.json` 和精简后的 `log.jsonl`，保留了验证曲线、记录步数、组命中率、非零优势组占比、命中排名和 KL，已移除主机名、绝对路径和权重。历史训练使用 PyTorch 2.5.1 的 CUDA 兼容构建，SFT 日志记录的 transformers 版本为 4.57.1；当前依赖文件选用与 PyTorch 2.5.1 兼容的 accelerate 1.10.1。8 卡 RL 的全局步数为每轮向上取整 36,259 / 32，共 1,134 步，两轮为 2,268 步；训练组宽 16 与评测束宽 20 分开设置。

[测速代码](code/recbench/cost.py) 每种批量预热 20 次，批量 1 的延迟取 P50、P95，批量推理使用实际批量除以耗时中位数。SASRec 和 TIGER 从全测试历史抽取请求，MiniOneRec 从前 512 条抽取，RL 仅由主进程测速。预热、最终评测、写检查点和成本测量都不计入训练卡时，RL 的候选生成属于训练。

### SID 冲突处理

上游码本有 15 组三段 SID 冲突，只在冲突组内比较标题：11 组为同标题商品，合并并保留编号最小者；其余 4 组的 9 件商品追加第四段区分码。不按标题全局合并，因为抓取异常和规格差异都可能产生同名商品。最终目录为 3,675 件商品、563 个有效 token，编号 0 用作 padding。合并使「目标等于历史最后一件商品」的测试记录从 122 条增至 197 条，主评测保留这些记录。实现见 [official.py](code/recbench/official.py) 的 `resolve_collisions`。主表使用上游码本；独立 RQ-VAE 实验使用上游商品嵌入，下面只训练前 500 个代表商品以验证数据和算法连通，输出目录需与主表码本分开：

```bash
python scripts/prepare_data.py --with-embeddings
cd code
python -m semid.build --data_dir ../data --out ../runs/rq_smoke \
    --limit 500 --epochs 2 --eval_every 1 --device cpu
```