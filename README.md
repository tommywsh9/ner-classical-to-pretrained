# NER: From Classical to Pretrained

A controlled, like-for-like comparison of **classical, neural, and pretrained**
approaches to **Named Entity Recognition (NER)**, on English (**CoNLL-2003**) and
Chinese (**MSRA**), under one shared data pipeline and evaluator. The centerpiece
is a **from-scratch linear-chain CRF layer** (forward algorithm + Viterbi, verified
against brute-force enumeration) that is reused by both the BiLSTM and BERT taggers,
so that "with vs. without CRF" is a clean, controlled ablation.

## Highlights

- **Six models across four paradigms** evaluated on identical splits, tagging
  scheme, and scorer — a genuinely fair comparison.
- **CRF layer implemented from scratch** and unit-tested against brute-force
  enumeration of all label sequences (partition function and Viterbi path match
  to numerical precision).
- **Beyond F1**: we also report the rate of *structurally illegal BIO
  transitions*, which isolates what the CRF layer contributes (structural
  validity) from what the encoder contributes (accuracy).
- **Bilingual**: English word-level and Chinese character-level NER.

## Method ladder

| Paradigm | Model | Implementation |
|---|---|---|
| Generative | HMM | from scratch (counts + Viterbi) |
| Discriminative | Feature CRF | `sklearn-crfsuite` + hand-crafted features |
| Neural | BiLSTM (softmax) | from scratch (PyTorch) |
| Neural | **BiLSTM-CRF** | **from scratch (emission + transition, forward algo, Viterbi)** |
| Pretrained | BERT / BERT-CRF | HuggingFace fine-tuning |

## Results (entity-level F1, %)

| Model | CoNLL-2003 (en) | MSRA (zh) |
|---|---|---|
| HMM | 58.78 | 50.80 |
| Feature CRF | 79.65 | 82.79 |
| BiLSTM (softmax) | 83.20 | 78.62 |
| BiLSTM-CRF | 82.84 | 85.28 |
| BERT | **90.98** | **94.39** |
| BERT-CRF | 90.58 | 93.87 |

**Key findings.** (1) The largest single jump is HMM → feature CRF (+20.9 on
CoNLL, +32.0 on MSRA): generative independence assumptions are costly. (2) The CRF
layer cuts the illegal-transition rate by ~100× (BiLSTM 2.97‰ → 0.02‰ on CoNLL,
3.30‰ → 0‰ on MSRA); its F1 effect is dataset-dependent (neutral on CoNLL, +6.7 on
MSRA). (3) Character features add +5.7 F1 and GloVe initialization +2.8. (4) BERT
is best on both languages. Full tables and the figure are in
[`results/summary.md`](results/summary.md) and
[`results/f1_comparison.png`](results/f1_comparison.png).

## Repository structure

```
.
├── src/ner/
│   ├── data.py          # loading, BIO, vocab/char vocab, batching
│   ├── metrics.py       # seqeval evaluation + illegal-transition rate
│   ├── models/          # hmm, crf_feature, crf (layer), bilstm_crf, bert_tagger
│   ├── train.py         # unified training/eval entry (YAML-driven)
│   └── ...
├── scripts/             # download_data, run_all, make_summary, env.sh
├── configs/             # one YAML per experiment
└── results/             # metrics (JSON), summary, comparison figure
```

## Setup & reproduction

The datasets and GloVe vectors are **not** committed; they are fetched by a script.

```bash
# 1. Environment (PyTorch with CUDA; tested on RTX 5090 / sm_120, torch 2.12 cu13)
conda create -n ner python=3.11 -y && conda activate ner
pip install torch
pip install -r requirements.txt

# 2. Download + normalize CoNLL-2003 and MSRA (writes data/*/*.jsonl)
python scripts/download_data.py

# 3. Run a single experiment
python -m src.ner.train --config configs/bilstm_crf_conll.yaml

# 4. Run the full suite and regenerate tables/figure
python scripts/run_all.py
python scripts/make_summary.py
```

`scripts/env.sh` optionally points pip/HuggingFace at mirrors and clears proxies
for restricted networks.

## Evaluation

All models share one `seqeval`-based scorer (`src/ner/metrics.py`): entity-level
precision/recall/F1 under exact span+type matching, plus the illegal BIO
transition rate. Routing every model through the same pipeline is what makes the
comparison fair.

## License

Released for research and educational use. Datasets retain their original
licenses and are downloaded separately.
