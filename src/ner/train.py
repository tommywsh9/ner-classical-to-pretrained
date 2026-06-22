"""统一训练/评测入口:一个 YAML 配置驱动所有模型。

model 取值:hmm | crf_feature | bilstm | bilstm_crf | bert | bert_crf
用法:python -m src.ner.train --config configs/bilstm_crf_conll.yaml
结果(配置 + 指标 + 分类型报告)写入 results/<name>.json。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import (Vocab, build_label_list, make_collate, read_dataset,
                   TorchNERDataset)
from .metrics import detailed_report, entity_metrics, illegal_transition_rate

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"
NEURAL = {"bilstm", "bilstm_crf", "bert", "bert_crf"}


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ids_to_labels(seqs, id2label):
    return [[id2label[i] for i in seq] for seq in seqs]


# ----------------------------- 经典模型 ----------------------------- #
def run_classic(cfg, data, labels):
    from .models.hmm import HMMTagger
    from .models.crf_feature import FeatureCRF

    train, test = data["train"], data["test"]
    Xtr = [e["tokens"] for e in train]; Ytr = [e["tags"] for e in train]
    Xte = [e["tokens"] for e in test]; Yte = [e["tags"] for e in test]

    if cfg["model"] == "hmm":
        model = HMMTagger(smoothing=cfg.get("smoothing", 1e-3)).fit(Xtr, Ytr)
    else:
        model = FeatureCRF(c1=cfg.get("c1", 0.1), c2=cfg.get("c2", 0.1),
                           max_iter=cfg.get("max_iter", 100),
                           chinese=(cfg["dataset"] == "msra")).fit(Xtr, Ytr)
    preds = model.predict(Xte)
    return Yte, preds


# ----------------------------- 神经模型 ----------------------------- #
def build_neural(cfg, data, labels, label2id, device):
    kind = cfg["model"]
    if kind.startswith("bilstm"):
        from .models.bilstm_crf import BiLSTMTagger
        lower = (cfg["dataset"] == "conll2003")
        wv = Vocab.build(data["train"], min_freq=cfg.get("min_freq", 1), lowercase=lower)
        cv = Vocab.build_chars(data["train"])
        word_dim = cfg.get("word_dim", 100)

        pretrained = None
        if cfg.get("pretrained") == "glove":
            from .data import load_glove
            gpath = cfg.get("glove_path", "data/glove/glove.6B.100d.txt")
            pretrained, found = load_glove(gpath, wv, word_dim)
            print(f"  GloVe: {found}/{len(wv)} 词命中", flush=True)

        def make_loader(split, shuffle):
            ds = TorchNERDataset(data[split], wv, cv, label2id, lowercase=lower)
            return torch.utils.data.DataLoader(ds, batch_size=cfg.get("batch_size", 32),
                                               shuffle=shuffle, collate_fn=make_collate())
        model = BiLSTMTagger(len(wv), len(cv), len(labels),
                             word_dim=word_dim,
                             char_cnn_dim=cfg.get("char_cnn_dim", 30),
                             hidden=cfg.get("hidden", 200),
                             dropout=cfg.get("dropout", 0.5),
                             use_char=cfg.get("use_char", True),
                             use_crf=kind == "bilstm_crf",
                             pretrained=pretrained).to(device)
        loaders = {s: make_loader(s, s == "train") for s in ["train", "validation", "test"]}
        return model, loaders, "bilstm"
    else:
        from transformers import AutoTokenizer
        from .models.bert_tagger import (BertTagger, encode_example,
                                         make_bert_collate)
        model_name = cfg.get("model_name",
                             "bert-base-chinese" if cfg["dataset"] == "msra"
                             else "bert-base-cased")
        tok = AutoTokenizer.from_pretrained(model_name)
        max_len = cfg.get("max_length", 256)

        class BDS(torch.utils.data.Dataset):
            def __init__(self, exs): self.exs = exs
            def __len__(self): return len(self.exs)
            def __getitem__(self, i):
                e = self.exs[i]
                return encode_example(e["tokens"], e["tags"], tok, label2id, max_len)

        def make_loader(split, shuffle):
            return torch.utils.data.DataLoader(
                BDS(data[split]), batch_size=cfg.get("batch_size", 16),
                shuffle=shuffle, collate_fn=make_bert_collate(tok.pad_token_id))
        model = BertTagger(model_name, len(labels), use_crf=kind == "bert_crf").to(device)
        loaders = {s: make_loader(s, s == "train") for s in ["train", "validation", "test"]}
        return model, loaders, "bert"


def neural_eval(model, loader, id2label, device, kind):
    model.eval()
    golds, preds = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if kind == "bilstm":
                pred = model.decode(batch["word"], batch["char"], batch["mask"],
                                    batch["lengths"])
                lens = batch["lengths"].tolist()
                gold = [batch["tag"][b, :lens[b]].tolist() for b in range(len(lens))]
            else:
                pred = model.decode(batch["input_ids"], batch["attention_mask"],
                                    batch["word_index"], batch["word_mask"])
                lens = batch["word_mask"].long().sum(1).tolist()
                gold = [batch["word_labels"][b, :lens[b]].tolist() for b in range(len(lens))]
            golds.extend(ids_to_labels(gold, id2label))
            preds.extend(ids_to_labels(pred, id2label))
    return golds, preds


def train_neural(cfg, model, loaders, id2label, device, kind):
    is_bert = kind == "bert"
    lr = cfg.get("lr", 3e-5 if is_bert else 1e-3)
    if is_bert:
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    epochs = cfg.get("epochs", 4 if is_bert else 30)
    clip = cfg.get("grad_clip", 5.0)
    patience = cfg.get("patience", 3 if is_bert else 6)

    best_f1, best_state, since_best = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time(); tot = 0.0
        for batch in loaders["train"]:
            batch = {k: v.to(device) for k, v in batch.items()}
            if kind == "bilstm":
                loss = model.loss(batch["word"], batch["char"], batch["tag"],
                                  batch["mask"], batch["lengths"])
            else:
                loss = model.loss(batch["input_ids"], batch["attention_mask"],
                                  batch["word_index"], batch["word_labels"],
                                  batch["word_mask"])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); tot += loss.item()
        g, p = neural_eval(model, loaders["validation"], id2label, device, kind)
        f1 = entity_metrics(g, p)["f1"]
        print(f"  epoch {ep:2d}  loss={tot/len(loaders['train']):.4f}  "
              f"dev_f1={f1:.4f}  ({time.time()-t0:.1f}s)", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            since_best = 0
        else:
            since_best += 1
            if since_best >= patience:
                print(f"  early stop at epoch {ep} (best dev_f1={best_f1:.4f})", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_f1


# ----------------------------- 主流程 ----------------------------- #
def run(cfg):
    set_seed(cfg.get("seed", 42))
    data = read_dataset(cfg["dataset"])
    labels = build_label_list(data["train"])
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    print(f"[{cfg['name']}] dataset={cfg['dataset']} model={cfg['model']} "
          f"labels={len(labels)}", flush=True)
    t0 = time.time()
    extra = {}
    if cfg["model"] not in NEURAL:
        gold, pred = run_classic(cfg, data, labels)
    else:
        device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        model, loaders, kind = build_neural(cfg, data, labels, label2id, device)
        model, best_dev = train_neural(cfg, model, loaders, id2label, device, kind)
        gold, pred = neural_eval(model, loaders["test"], id2label, device, kind)
        extra["best_dev_f1"] = best_dev

    m = entity_metrics(gold, pred)
    m["illegal_transition_rate"] = illegal_transition_rate(pred)
    report = detailed_report(gold, pred)
    elapsed = time.time() - t0
    print(f"[{cfg['name']}] TEST  P={m['precision']:.4f} R={m['recall']:.4f} "
          f"F1={m['f1']:.4f}  illegal={m['illegal_transition_rate']:.5f}  "
          f"({elapsed:.1f}s)", flush=True)
    print(report, flush=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = {"config": cfg, "metrics": m, "report": report,
           "elapsed_sec": elapsed, **extra}
    (RESULTS_DIR / f"{cfg['name']}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    run(cfg)


if __name__ == "__main__":
    main()
