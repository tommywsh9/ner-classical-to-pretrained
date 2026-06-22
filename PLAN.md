# 设计笔记:命名实体识别(NER)经典→神经→预训练对比

> 方法对比项目的设计与进度记录(NER / 序列标注)。

## 目标
搭一条 **方法对比阶梯**,统一在实体级 F1 上比较,核心是**从零实现 BiLSTM-CRF(含 CRF 层)**。
双语数据:**英文 CoNLL-2003 + 中文 MSRA**。

## 方法阶梯
| 层级 | 方法 | 实现方式 | 角色 |
|---|---|---|---|
| T0 经典统计 | HMM(生成式) | 从零(计数 + Viterbi) | 最老基线 |
| T0 经典统计 | 特征 CRF(判别式) | sklearn-crfsuite + 手工特征 | 神经前 SOTA |
| T1 神经 | BiLSTM(softmax) | 从零 | 无结构约束对照 |
| T1 神经 | **BiLSTM-CRF** ⭐ | **从零(发射+转移、前向算法、Viterbi)** | 项目核心 |
| T2 预训练 | BERT / BERT-CRF | HuggingFace 微调 | 现代天花板 |

## 消融
- CRF 层 开/关(F1 + 非法 BIO 转移率)
- 字符级编码(char-CNN/LSTM)开/关
- 预训练词向量(GloVe / 腾讯中文词向量)vs 随机初始化
- 各实体类型分项 P/R/F1 + 错误分析

## 评测
实体级 P/R/F1(seqeval),所有方法共用同一评测脚本;标注体系 BIO/BIOES。

## 阶段
- [x] 0. 环境(torch 2.12+cu130 @ 5090, sm_120 验证通过)+ 数据加载 + BIO + seqeval
- [x] 1. 经典基线:HMM(从零)+ 特征 CRF
- [x] 2. 神经核心:BiLSTM → 自实现 CRF 层(暴力对拍验证)→ BiLSTM-CRF + 字符编码
- [x] 3. 预训练:BERT / BERT-CRF(子词对齐)
- [x] 4. 消融(CRF/char/GloVe)+ 总表 + 错误分析 + 柱状图
- [x] 5. 结果汇总(总表 / 柱状图)+ 仓库整理

## 最终结果(实体级 F1 %)
| 方法 | CoNLL-2003 | MSRA |
|---|---|---|
| HMM | 58.78 | 50.80 |
| 特征 CRF | 79.65 | 82.79 |
| BiLSTM (softmax) | 83.20 | 78.62 |
| BiLSTM-CRF | 82.84 | 85.28 |
| BERT | **90.98** | **94.39** |
| BERT-CRF | 90.58 | 93.87 |

消融(CoNLL):BiLSTM-CRF 82.84 → 去字符 77.07 → 加 GloVe 85.64。
CRF 非法 BIO 转移率:BiLSTM 2.97‰→CRF 0.02‰(CoNLL),3.30‰→0‰(MSRA)。
完整数据见 `results/summary.md`。

## 交付物
- 代码仓库(本目录):可复现脚本 + 结果(`results/`)

## 环境约定
- GPU:2× RTX 5090(Blackwell sm_120),driver 590.x
- conda env:`ner`(Python 3.11)
- 下载:`source scripts/env.sh`(绕开自带代理,清华 PyPI + hf-mirror)
