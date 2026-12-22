# 推荐系统三方对比：SASRec / TIGER / MiniOneRec

[English](README.en.md) | 中文

## 一句话概括

在同一个商品目录（3,675 件）、同一时间切分和同一评测器下，对比三种推荐范式——ID 打分（SASRec）、语义 ID 生成（TIGER）和预训练语言模型生成（MiniOneRec）——的排序质量、收益来源与计算成本。数据来自 Amazon Reviews 2023 的 `Industrial_and_Scientific` 子集，单种子；训练与评测代码、脱敏实验记录和图表均在本仓库。

| 配置 | test NDCG@10 | 参数量 | 累计训练卡时 |
|---|---:|---:|---:|
| SASRec d256 | 0.1080 | 2.52 M | 0.00101 |
| TIGER d128 | 0.0964 | 1.93 M | 0.01840 |
| MiniOneRec SFT | 0.1061 | 494.29 M | 1.89355 |
| MiniOneRec SFT + RL | 0.1131 | 494.29 M | 5.91461 |

三个问题的简要回答：增益集中在长尾和腰部商品（[问题 1](#问题-1增益出现在哪些样本上)）；宽度扫描中验证集最高点在 SASRec d256、TIGER d128（[问题 2](#问题-2加宽模型带来什么变化)）；GRPO 收益随可训练参数增加而增大，末 12 层和全参数有正收益，低秩适配器没有（[问题 3](#问题-3在哪些配置上观察到-rl-收益)）。

## 我做了什么

上游 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 提供了数据集、语义 ID 码本和 SFT + GRPO 训练配方。本仓库其余部分为独立完成：

- **统一的数据加载与评测器**：同一套商品编号与切分，全目录候选、不采样负例；按商品热度、历史长度、冷/暖用户分层，同时报告按样本和按用户等权的指标，并检查生成式模型的无效率和重复率。见 [code/recbench/data.py](code/recbench/data.py)、[code/recbench/evaluator.py](code/recbench/evaluator.py)。
- **SID 冲突处理**：官方码本有 15 组三段 SID 冲突，只在冲突组内比较标题——同标题合并、不同标题追加第四段区分码，3,686 件商品归并为 3,675 件。见 [code/recbench/official.py](code/recbench/official.py) 的 `resolve_collisions` 与 [test_semid.py](code/tests/test_semid.py) 的 `test_resolve_collisions_reduces_groups`。
- **SASRec 与 TIGER 的重实现**：按论文实现模型与训练流程，共用上述数据加载和评测器；TIGER 的束搜索受前缀树约束，保证只生成合法商品。见 [code/sasrec/](code/sasrec/)、[code/tiger/](code/tiger/) 与 [code/tiger/trie.py](code/tiger/trie.py)。
- **MiniOneRec 的 SFT 与 GRPO**：四个 SFT 任务（历史→SID、标题→SID、SID→标题、历史→标题）、层冻结与 LoRA 两种可训练范围、组内排序奖励、KL 惩罚与参考模型同步。见 [code/minionerec/](code/minionerec/) 与 [test_minionerec.py](code/tests/test_minionerec.py)、[test_minionerec_rl.py](code/tests/test_minionerec_rl.py)。
- **容量扫描与按验证集选模**：SASRec、TIGER 各四个宽度，选择规则只读取验证集指标。见 [scripts/benchmark.py](scripts/benchmark.py)、[scripts/collect_capacity.py](scripts/collect_capacity.py)。
- **成本与不确定性**：训练卡时、推理延迟与吞吐的测量，以及按用户成组重采样的配对 bootstrap 区间。见 [code/recbench/cost.py](code/recbench/cost.py)、[scripts/check_predictions.py](scripts/check_predictions.py)。
- **复现流水线与 CI**：从快照重放任意一次运行，离线重建全部结果表和图表；CI 在 CPU 上跑单元测试并校验报表可重建。见 [scripts/reproduce.py](scripts/reproduce.py)、[scripts/collect_results.py](scripts/collect_results.py)、[scripts/make_figures.py](scripts/make_figures.py)、[.github/workflows/tests.yml](.github/workflows/tests.yml)。

过程中定位并修复了两个只在特定配置下出现的问题：只训 LoRA 时冻结新增 SID token 的嵌入会让模型停留在随机水平，需要同时解冻 SID 行并提高学习率；参考模型与策略的参数原本按位置配对，加入 LoRA 参数后会整体错位，已改为按参数名配对。对应测试为 [test_minionerec.py](code/tests/test_minionerec.py) 的 `test_lora_trains_new_sid_embedding_rows` 和 [test_minionerec_rl.py](code/tests/test_minionerec_rl.py) 的 `test_sync_ref_mixup`。

## 从序列建模到两类生成式推荐

推荐系统的主流建模范式在过去十年经历了两次明显的转移。

**从协同过滤到序列建模。** 矩阵分解一类的方法把用户与物品压成静态向量，交互顺序被忽略。
GRU4Rec（2016）把会话当作序列用 RNN 建模；SASRec（2018）改用因果自注意力，在「预测下一个
物品」这一目标上同时获得长程依赖建模与并行训练的能力，此后长期作为序列推荐的强基线。
这一类方法的共同点是：**物品是词表中的一个 ID，模型输出是词表上的打分分布**。它训练与推理
都很便宜，但每件商品的表示必须由数据单独训练——交互稀疏的长尾商品因此难以学好。

**第一次生成式转移：把推荐改写为序列到序列。** TIGER（2023）不再对 ID 打分，而是先为每件
商品生成一个**语义 ID**：用商品文本的 embedding 训练 RQ-VAE，逐层量化成若干码字组成的元组
（如 `<a_12><b_45><c_7>`），再用编码器-解码器直接生成目标商品的语义 ID。这一形式带来两个
直接后果：语义相近的商品共享前缀码字，未在训练中出现过的商品也能落在码本树的某个叶子上；
解码可借助前缀树约束，保证只生成合法商品。

**第二次生成式转移：把 LLM 搬进推荐。** MiniOneRec（2025）沿同一条路再进一步，不从零训练
编解码器，而是取一个预训练语言模型（Qwen2.5-0.5B），把语义 ID 作为新 token 加入词表，在 SFT 中联合训练
「历史→SID」「标题→SID」「SID→标题」「历史→目标标题」，再用 GRPO 继续优化推荐任务。
本实验使用上游提供的语义 ID，并对冲突的商品做统一处理。

三种范式因此构成一条清晰的对照线：ID 打分 → 语义 ID 生成 → 预训练语言模型生成。它们的
训练目标、可用信息和计算成本均有差异。

## 本实验的目的与意义

在相同的商品目录、切分与评测器下，比较不同推荐方法的排序质量和计算开销。三个问题分别是增益集中在哪些样本、扩大模型宽度会带来什么变化，以及不同微调范围下加入 GRPO 的效果。现有对照无法单独识别预训练、商品语义或参数量的因果作用。

## 被比较的三个系统

| 方案 | 预测方式 | 参数量 |
|---|---|---:|
| SASRec d256 | 对全部商品向量打分 | 2.52 M |
| TIGER d128 | 编码器与解码器生成语义 ID | 1.93 M |
| MiniOneRec | 基于 Qwen2.5-0.5B 生成语义 ID | 494.29 M |

使用 Amazon Reviews 2023 的 `Industrial_and_Scientific` 时间窗子集。原始目录有 3,686 件商品，经 SID 冲突处理后共 3,675 件。训练有 36,259 个预测目标，验证和测试分别有 4,532 和 4,533 条样本。

## 主结果

![四项配置在测试集上的 Recall 和 NDCG](figures/fig1_main_results.svg)

| 配置 | valid NDCG@10 | test Recall@10 | test NDCG@10 | 用户等权 NDCG@10 | 累计训练卡时 |
|---|---:|---:|---:|---:|---:|
| SASRec d256 | 0.1169 | 0.1496 | 0.1080 | 0.0707 | 0.00101 |
| TIGER d128 | 0.1031 | 0.1383 | 0.0964 | 0.0620 | 0.01840 |
| MiniOneRec SFT | 0.1164 | 0.1482 | 0.1061 | 0.0680 | 1.89355 |
| MiniOneRec SFT + RL | 0.1213 | 0.1518 | 0.1131 | 0.0731 | 5.91461 |

**选择规则**采用验证集 NDCG@10。每次运行先选检查点，SASRec 和 TIGER 再分别从四个宽度中选配置。MiniOneRec 主表固定为全参数训练，其他微调范围单独报告。旧版曾查看测试集并据此选宽度。本表按验证集规则重新整理相同的历史记录，属于回顾性分析。详见[宽度扫描](results/capacity.md)与[全部 23 次运行](results/summary.md)。

**按用户配对比较**覆盖 1,987 名测试用户。全参数 SFT + RL 相对 SFT 的 NDCG@10 增加 0.00706，95% bootstrap 区间为 [0.00316, 0.01089]。Recall@10 增加 0.00353，区间为 [−0.00342, 0.01019]，包含零。相对 SASRec 的 NDCG@10 增加 0.00511，区间为 [0.00053, 0.00968]。这些区间只反映给定模型下测试用户的抽样波动，未覆盖训练随机性和选模偏差。[统计口径](NOTES.md) · [区间数据](results/paired.json)

![参数量和累计训练卡时](figures/fig7_compute.svg)

训练卡时为训练循环用时乘参与卡数，不含验证、最终评测和测速。SASRec、TIGER、SFT 各使用一张卡，RL 使用八张卡。RL 阶段消耗 4.02106 卡时，累计值还包含 SFT。训练时间不含上游预训练和码本生成。

### 推理成本

| 配置 | 单请求 P50 / P95（ms） | 延迟测量次数 | 吞吐测试批量 | 样本/秒 |
|---|---:|---:|---:|---:|
| SASRec d256 | 2.40 / 2.42 | 200 | 256 | 98,186.3 |
| TIGER d128 | 42.72 / 42.96 | 50 | 256 | 3,561.9 |
| MiniOneRec SFT | 213.05 / 215.06 | 20 | 64 | 123.9 |
| MiniOneRec SFT + RL | 222.89 / 223.47 | 20 | 64 | 121.9 |

以上为历史运行中的单卡离线测速，含输入构造和 Top-20 回传，未计网络及服务排队。即使 RL 用多卡训练，单请求测速也只用一张卡。模型间的批量、抽样池和测量次数不同，吞吐量不可直接作同批量对比。MiniOneRec 的 P95 仅基于 20 次测量。更多细节见[成本说明](NOTES.md)和[完整记录](results/summary.csv)。

## 快速开始（CPU）

以下命令从仓库根目录运行，使用 Python 3.11。若只想重建已发表的图表，可直接跳到[复现](#复现)。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
python -m pip install -r requirements/cpu.txt
python scripts/prepare_data.py
python scripts/reproduce.py r5k_sasrec_s42 --device cpu
python scripts/collect_results.py --runs_dir runs
```

准备脚本从固定上游版本下载缺失的 5 个文件，校验 SHA-256 并导出码本。已有输入时可以加 `--offline`。获取前请阅读[第三方资源说明](THIRD_PARTY_NOTICES.md)。

这个示例使用 d64，主表使用 d256。在 CPU、四线程、PyTorch 2.5.1+cpu 的一次运行中耗时约 206 秒，最佳轮次 33，test Recall@10 为 0.1427，NDCG@10 为 0.1026。具体结果和时长随环境变化。运行目录包含 `best.pt`、`test_topk.npy`、`results.json` 和 `log.jsonl`，汇总见 `runs/report/summary.md`。重复实验可给复现脚本加 `--out runs/another`，汇总时使用相同目录。

## 评测协议

- 每条样本预测一个商品。候选空间包含全部 3,675 件商品，不采样负例，允许重复购买。SASRec 精确打分，TIGER 和 MiniOneRec 通过前缀树约束的束搜索近似检索，评测束宽 20。
- 使用[同一评测器](code/recbench/evaluator.py)计算 Recall 和 NDCG，K 取 5、10、20。单目标时 Recall 等于命中率。命中第 r 名时 NDCG 为 1 / log₂(r + 1)，r 从 1 开始，未命中为 0。非法编号不计命中，重复商品只取首次命中的位置，另报无效率和重复率。
- 测试样本按条平均，另列用户等权结果。冷用户表示训练阶段未见过该用户，测试时仍有非空历史。商品热度仅依赖训练交互，训练未见商品单列。
- 三个模型使用相同的测试历史。训练时 SASRec 按块预测，另外两种按目标滑窗。共有 4,014 个训练目标的 SASRec 上下文较短，约占 11.1%。可选的 `--train_context windows` 支持对齐训练历史，表中仍为原始分块结果。[详细协议](NOTES.md)

## 三个问题的回答

### 问题 1：增益出现在哪些样本上？

![按目标热度、历史长度和训练阶段是否见过用户分组](figures/fig4_strata.svg)

| test NDCG@10 | 头部 | 腰部 | 长尾 | 新商品 | 冷用户 | 暖用户 |
|---|---:|---:|---:|---:|---:|---:|
| 样本量 | 1,847 | 874 | 1,665 | 147 | 1,815 | 2,718 |
| SASRec d256 | 0.2267 | 0.0529 | 0.0149 | 0 | 0.1551 | 0.0766 |
| TIGER d128 | 0.2116 | 0.0378 | 0.0079 | 0 | 0.1450 | 0.0640 |
| MiniOneRec SFT | 0.2204 | 0.0514 | 0.0172 | 0.0024 | 0.1512 | 0.0759 |
| MiniOneRec SFT + RL | 0.2235 | 0.0650 | 0.0247 | 0.0145 | 0.1630 | 0.0798 |

相对 SASRec，SFT + RL 在长尾组的 NDCG@10 增加 0.0098，在腰部增加 0.0121，在头部下降 0.0032。以 Top-10 命中条数看，头部减少 37，腰部增加 9，长尾增加 35，新商品增加 3，总计从 678 增至 688。新商品只有 147 条样本。冷、暖用户的分组与商品分组重叠，不能将两者的增益相加。历史长度上限为 10，图中 10–19 桶实际仅含长度为 10 的样本。

### 问题 2：加宽模型带来什么变化？

![宽度和验证集、测试集 NDCG 的关系](figures/fig5_capacity_law.svg)

![各宽度的验证集曲线](figures/fig6_capacity_curves.svg)

各模型在扫描中固定深度、批量、学习率和 dropout，注意力头数随宽度调整。SASRec 验证集最高点在 d256。TIGER 验证集最高点在 d128，其 d256 的测试分 0.1030 更高，仍按验证规则选 d128。较宽配置往往较早到达验证峰值。现有扫描没有覆盖 494 M 的容量，也没有针对每个宽度重新调学习率，无法据此认定数据量已成为瓶颈。

### 问题 3：在哪些配置上观察到 RL 收益？

![可训练参数占比与加入 RL 前后的变化](figures/fig2_capacity.svg)

| SFT 与 RL 的可训练范围 | 占比 | SFT NDCG@10 | SFT + RL NDCG@10 | 差值 | 验证最优步 |
|---|---:|---:|---:|---:|---:|
| LoRA r8 q/v + SID | 0.21% | 0.1029 | 0.1029 | 0 | 0 |
| LoRA r32 qkvo + SID | 0.97% | 0.1033 | 0.1042 | +0.0009 | 2,268 |
| 末 4 层 + SID | 12.17% | 0.1022 | 0.1022 | 0 | 0 |
| 末 12 层 + SID | 36.31% | 0.1073 | 0.1121 | +0.0048 | 2,268 |
| 全参数 | 100% | 0.1061 | 0.1131 | +0.0071 | 2,268 |

差值由未舍入数值计算。RL 用验证集在第 0、1,134 和 2,268 步间选择，最优步为 0 表示回退到 SFT 起点。表中的零增益表示所选检查点相同。末 12 层的验证 NDCG@10 为 0.1230，高于全参数的 0.1213。主表展示全参数训练这条固定路线。

![训练过程中三个评测点的验证表现](figures/fig3_rl_curves.svg)

![按 20 个日志点平滑的组命中率和 KL](figures/fig8_rl_dynamics.svg)

`hit@16` 衡量一组 16 个互异候选中包含目标的组占比。单目标下一组至多一个正确候选。命中组通常具有非零的组内优势，无命中组的奖励全部为零。末 4 层与全参数配置在 227 个记录点的组命中率均值分别为 0.9409、0.4451。相应记录中的非零优势组占比与组命中率一致。高命中率本身不能证明训练饱和、优势消失或 KL 主导更新。

另有两组探索性对照。LoRA r8 冻结与训练 SID 嵌入的 SFT 分数分别为 0.0015 和 0.1029，同时学习率从 0.0003 改为 0.001。移除 `seq2title` 后 SFT 分数从 0.1061 变为 0.1038，每轮对齐样本也从 43,580 变为 7,321。两组都存在同时变化的因素，后续可用[单变量消融](NOTES.md)检验。

## 复现

### 离线重建结果和八张图

在 Python 3.11 环境中执行。这里只读取[脱敏实验记录](results/snapshot/)，无需获取训练数据、权重或安装 PyTorch。

```bash
python -m pip install -r requirements/plots.txt
python scripts/collect_results.py
python scripts/collect_capacity.py
python scripts/make_figures.py
```

生成 [summary.csv](results/summary.csv)、[summary.md](results/summary.md)、[capacity.md](results/capacity.md) 和八张 SVG。新训练只需要运行 `python scripts/collect_results.py --runs_dir runs`，自动发现任意直接子目录中的结果，缺少有效记录时退出并保留原汇总。重建全套图表需要完整的扫描和 RL 日志。

### 主表训练

使用单独的 Python 3.11 虚拟环境，为本机安装匹配的 PyTorch 2.5.1 加速版，再安装其余依赖。训练前准备 [Qwen2.5-0.5B 基座权重](https://huggingface.co/Qwen/Qwen2.5-0.5B)和分词器。SASRec 和 TIGER 无需 Qwen。下列命令从项目根目录执行。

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

`reproduce.py --help` 列出全部配置，给运行名追加 `--dry-run` 可预览实际命令。历史 RL 使用 8 卡，全局每步 32 个 prompt，组大小 16。加 `--rl-cards 1` 可单卡运行，运行时长、峰值显存与数值轨迹可能改变。全参数 SFT 历史峰值约 36.8 GiB，RL 主进程约 16.6 GiB。复现脚本读取记录中的 `--align_ratio 0 --skip_zero_adv 0 --kl_cap 0`，两轮共 2,268 步。LoRA 运行自动选择 `best_merged.pt`。

### 本地测试

```bash
python -m pip install -r requirements/test.txt
cd code
python -m unittest tests.test_semid tests.test_sasrec tests.test_tiger tests.test_reproduction
python -m unittest tests.test_minionerec
python -m unittest tests.test_minionerec_rl
```

测试前安装 CPU 依赖，带权重测试还需要完整依赖和 `QWEN_DIR`。两个 MiniOneRec 模块建议逐个执行并预留约 20 GiB 内存及足够的临时磁盘空间。未配置权重时会跳过依赖它的用例。分布式测试需要本地回环端口。

## 仓库结构

- [code/](code/) 包含数据加载、评测、码本、模型和单元测试。
- [scripts/](scripts/) 包含数据准备、训练复现、结果汇总、预测复核和绘图脚本。
- [results/](results/) 包含实验记录和汇总，图表位于 [figures/](figures/)。
- `data/official/` 和 `artifacts/semid_official/` 由数据准备脚本在本地生成。

## 已知局限

仅报告一个品类、一个时间窗和一个训练种子（42）。历史长度上限为 10，结论限于这套离线协议。用户配对区间不能代替独立数据复验。预训练、语义 ID、模型规模和额外对齐任务的作用尚未单独识别。推理数字仅适用于本次硬件与测量方式。

## 与上游工作的关系及引用

本仓库使用 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 公开发布的数据集、语义 ID 码本与训练配方（SFT + GRPO），并在其基础上
补做了三点：把 SASRec 与 TIGER 纳入同一评测口径、加入容量扫描（见问题 2）、以及基于分群的
结果分析（见问题 1）。三个模型均按各自论文重新实现，未复制各论文的参考实现；共用同一套数据加载与
评测器，以保证口径一致。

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
```

数据、上游语义 ID、嵌入和模型权重的来源及许可见[第三方资源说明](THIRD_PARTY_NOTICES.md)。本项目代码采用 [MIT 许可](LICENSE)。
