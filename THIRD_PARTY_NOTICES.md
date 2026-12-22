# 第三方资源

本项目代码的 MIT 许可见 [LICENSE](LICENSE)。下列资源有各自的许可或使用条件。

| 资源 | 来源与使用范围 |
|---|---|
| Amazon Reviews 2023 | [项目主页](https://amazon-reviews-2023.github.io/) 和 [数据卡](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)。使用 Industrial_and_Scientific 子集的交互、商品标题及元数据。引用 Hou 等人的 *Bridging Language and Items for Retrieval and Recommendation*。 |
| MiniOneRec | [指定版本的数据目录](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/data/Amazon) 提供切分、商品索引和可选嵌入。上游代码采用 [Apache-2.0](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/LICENSE)。本项目在本地解决 SID 冲突并重新编号。 |
| Qwen2.5-0.5B | [模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B) 和 [Apache-2.0 许可](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/LICENSE)。仅 MiniOneRec 训练与带权重测试需要。 |
| Qwen3-Embedding-0.6B | [模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)。可选的独立文本编码实验使用。 |

上游代码的许可证不能单独证明第三方商品文本、交互和派生文件的再分发权。请在获取和使用前核对来源条款。源码归档排除数据、码本和权重，公开的实验记录只含配置、汇总指标和训练曲线。6 份上游文件的版本和 SHA-256 值见 [数据清单](configs/official.json)，其中商品嵌入仅在指定 --with-embeddings 时获取。

本仓库不包含数据、码本和权重，均由 `scripts/prepare_data.py` 从上游获取并在本地生成。
