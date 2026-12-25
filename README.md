# 生成式推荐比传统推荐更好吗？——SASRec、TIGER 与 MiniOneRec 的统一评测

生成式推荐把「预测下一个商品」改写为生成语义 ID 或文本，近年形成了两条路线：以 TIGER 为代表的语义 ID 生成，和以 OneRec、MiniOneRec 为代表、直接借助预训练语言模型的生成。它们宣称能借助商品语义和语言知识改善长尾与冷启动，但各工作使用的商品目录、码本、训练数据和算力规模不同，难以判断增益来自哪里、代价有多大。本仓库在同一个商品目录（3,675 件商品）、同一时间切分和同一评测器下，比较传统 ID 打分的 SASRec 与两条路线的代表模型，回答三个问题：增益出现在哪些样本上、加宽模型带来什么变化，以及不同微调范围下加入 GRPO 是否有效。数据来自 Amazon Reviews 2023 的 `Industrial_and_Scientific` 子集，单种子实验；训练与评测代码、脱敏实验记录和图表均在本仓库。

## 背景

### 三种方法

**传统范式：ID 打分。** 主流序列推荐把商品当作词表中的一个 ID，为每件商品学习嵌入并在词表上输出打分分布。GRU4Rec（Hidasi et al., 2016）用 RNN 建模会话；SASRec（Kang & McAuley, 2018）改用因果自注意力预测下一个商品，训练和推理便宜，但商品表示只能从交互数据学习，交互稀疏的长尾和冷启动商品难以学好，模型也无法利用商品文本中的语义与语言知识。生成式推荐由此提出：把目标从「在词表上打分」改为「逐个生成商品标识」，让文本语义和预训练知识进入推荐。

- **生成式路径一：语义 ID 生成（TIGER 等）。** TIGER（Rajput et al., 2023）先用商品文本 embedding 训练 RQ-VAE（Lee et al., 2022），把每件商品逐层量化为若干码字组成的元组（如 `<a_12><b_45><c_7>`），再用编码器-解码器生成目标商品的语义 ID。语义相近的商品共享前缀码字，解码可用前缀树约束，保证只生成合法商品。LC-Rec（Zheng et al., 2024）进一步把语义 ID 与语言模型结合。
- **生成式路径二：借助语言模型的生成（P5、OneRec、MiniOneRec 等）。** P5（Geng et al., 2022）把多种推荐任务统一成文本到文本的生成；OneRec（Deng et al., 2025）将生成式检索与排序统一，并用迭代偏好对齐优化；MiniOneRec（Kong et al., 2025）提供开源实现，以 Qwen2.5-0.5B 为骨干，把语义 ID 作为新 token 加入词表，在 SFT 中联合训练「历史→SID」「标题→SID」「SID→标题」「历史→目标标题」，再用 GRPO 继续优化推荐任务。本实验比较的 MiniOneRec 属于这条路线，使用上游提供的语义 ID，并对冲突商品做统一处理。

上游 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 提供数据集、语义 ID 码本和 SFT + GRPO 训练配方。本仓库在此之上实现统一的数据加载与评测器、SID 冲突处理、按论文重实现的 SASRec 与 TIGER、前缀树约束解码、层冻结与 LoRA 两种可训练范围、容量扫描、训练与推理成本测量，以及从快照重放运行并离线重建全部图表的脚本。

### 数据与评测

数据为 Amazon Reviews 2023 的 `Industrial_and_Scientific` 时间窗子集，切分与语义 ID 码本取自 MiniOneRec 的固定版本。目录原有 3,686 件商品，经 SID 冲突处理后为 3,675 件；训练 36,259 个预测目标，验证 4,532 条，测试 4,533 条（1,987 名用户），历史长度上限为 10。

- 每条样本在全部 3,675 件商品中预测一个，不采样负例，允许重复购买；SASRec 精确打分，TIGER 与 MiniOneRec 使用前缀树约束的束搜索（评测束宽 20）。
- 三种方法用[同一评测器](code/recbench/evaluator.py)计算 Recall 与 NDCG@K（K = 5、10、20），按样本平均并另报用户等权结果；单目标时 Recall 即命中率，命中第 r 名时 NDCG 为 1 / log₂(r + 1)。商品按训练热度分层，训练未见商品单列；冷用户指训练阶段未出现、但测试时有非空历史的用户。
- 三个模型使用相同的测试历史。训练时 SASRec 按块预测，另外两种按目标滑窗，4,014 个训练目标（约 11.1%）的 SASRec 上下文较短；`--train_context windows` 可对齐训练历史，表中仍为原始分块结果。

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

配置按验证集 NDCG@10 选择：每次运行先选检查点，SASRec 和 TIGER 再从四个宽度中选一个。旧版曾查看测试集并据此选宽度，本表按验证集规则重新整理相同的历史记录，属于回顾性分析。配对区间只反映给定模型下测试用户的抽样波动，未覆盖训练随机性和选模偏差。[宽度扫描](results/capacity.md) · [全部 23 次运行](results/summary.md) · [区间数据](results/paired.json)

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

相对 SASRec，SFT + RL 在长尾组的 NDCG@10 增加 0.0098，在腰部增加 0.0121，在头部下降 0.0032；Top-10 命中总数从 678 增至 688，其中新商品增加 3 条，但该组只有 147 条样本。冷、暖用户分组与商品分组重叠，不能将两者的增益相加。历史长度上限为 10，图中 10–19 桶实际只含长度为 10 的样本。

### 问题 2：加宽模型带来什么变化？

![宽度和验证集、测试集 NDCG 的关系](figures/fig5_capacity_law.svg)

![各宽度的验证集曲线](figures/fig6_capacity_curves.svg)

扫描中固定深度、批量、学习率和 dropout，注意力头数随宽度调整。SASRec 的验证集最高点在 d256；TIGER 在 d128，其 d256 的测试分 0.1030 更高，但仍按验证规则选 d128。较宽配置往往更早到达验证峰值。现有扫描没有覆盖 494 M 的容量，也没有针对每个宽度重新调学习率，无法据此认定数据量已成为瓶颈。

### 问题 3：在哪些配置上观察到 RL 收益？

![可训练参数占比与加入 RL 前后的变化](figures/fig2_capacity.svg)

| SFT 与 RL 的可训练范围 | 占比 | SFT NDCG@10 | SFT + RL NDCG@10 | 差值 | 验证最优步 |
|---|---:|---:|---:|---:|---:|
| LoRA r8 q/v + SID | 0.21% | 0.1029 | 0.1029 | 0 | 0 |
| LoRA r32 qkvo + SID | 0.97% | 0.1033 | 0.1042 | +0.0009 | 2,268 |
| 末 4 层 + SID | 12.17% | 0.1022 | 0.1022 | 0 | 0 |
| 末 12 层 + SID | 36.31% | 0.1073 | 0.1121 | +0.0048 | 2,268 |
| 全参数 | 100% | 0.1061 | 0.1131 | +0.0071 | 2,268 |

差值由未舍入数值计算。RL 用验证集在第 0、1,134 和 2,268 步之间选择，最优步为 0 表示回退到 SFT 起点，零增益表示所选检查点相同。末 12 层的验证 NDCG@10 为 0.1230，高于全参数的 0.1213；主表展示全参数这条固定路线。

![训练过程中三个评测点的验证表现](figures/fig3_rl_curves.svg)

![按 20 个日志点平滑的组命中率和 KL](figures/fig8_rl_dynamics.svg)

训练日志中，`hit@16` 衡量一组 16 个互异候选包含目标的组占比。末 4 层与全参数配置在 227 个记录点的均值分别为 0.9409 和 0.4451，与非零优势组占比一致；高命中率本身不能证明训练饱和、优势消失或 KL 主导更新。

### 已知局限

仅报告一个品类、一个时间窗和一个训练种子（42）。历史长度上限为 10，结论限于这套离线协议。用户配对区间不能代替独立数据复验。预训练、语义 ID、模型规模和额外对齐任务的作用尚未单独识别。推理数字仅适用于本次硬件与测量方式。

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

### 后续单变量消融

现有两组探索性对照同时改变了多个因素，未计入主结论：LoRA r8 冻结与训练 SID 嵌入的 SFT 分数分别为 0.0015 和 0.1029，同时学习率从 0.0003 改为 0.001；移除 `seq2title` 后 SFT 分数从 0.1061 变为 0.1038，每轮对齐样本从 43,580 变为 7,321。下表是单变量实验设计建议，尚无新增结果；先在验证集比较，保持相同的划分、码本和评测器。

| 问题 | 改动与控制 | 建议观察 |
|---|---|---|
| SID 嵌入是否需要训练 | 固定 LoRA r8、q/v、alpha 16 和学习率 0.001，只切换 `--lora_train_sid 0/1` | SID 行梯度、验证 NDCG@10、长尾命中率 |
| 排序惩罚是否带来额外收益 | 从同一个全参数 SFT 检查点启动，固定组宽、KL、参考模型同步和优化步数，只切换 `--reward rule/ranking` | 验证 NDCG@10、Recall@10、目标在束内的名次、非零优势组占比 |
| 历史到标题的对齐任务有何贡献 | 移除 `seq2title` 时用其他对齐任务重采样补齐每轮样本，保持推荐样本、更新次数和学习率计划一致，另报监督 token 数 | 冷用户与长尾分群、整体排序、训练开销 |
| 预训练初始化是否有贡献 | 同结构、词表、对齐数据和优化预算，比较 `--init pretrained/random`。先比较 SFT，避免同时改变 RL | 学习曲线、达到相同验证分所需步数和最终验证指标 |
| 更宽的搜索束是否值得 | 固定同一个检查点与同一批测试请求，评测束宽取 20、40、80，均截到 Top-20，对照时关闭训练过程差异 | NDCG@10、P50/P95、吞吐和推理显存，独立报告搜索成本 |
