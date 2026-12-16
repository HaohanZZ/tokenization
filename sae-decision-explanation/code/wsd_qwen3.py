"""线 ③：更强 WSD / LLM 语义表补全（Qwen3-1.7B）。

A) 多义项分析：wordnet 标注词的全部 synset lexname 分布 + 多数义项标签（vs 第一义项）
B) 上下文 WSD 分类器：Qwen3 layer14 hidden → 47 类；按 token id 划分 train/val；补全 OOV
C) LLM 标注：Qwen3-1.7B few-shot 分类；先在 wordnet 词上验证一致率，再标高频 OOV 词

产出：artifacts/wsd_qwen3.json、artifacts/token_to_lex_qwen3_v4.json
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = "F:/models/qwen3-1.7b"
TEXT = "F:/fmf-data/text/en-50mb.txt"


def main():
    import numpy as np
    import torch
    import torch.nn as nn
    from nltk.corpus import wordnet as wn
    from transformers import AutoTokenizer, AutoModelForCausalLM

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex_qwen3.json").read_text(encoding="utf-8"))
    lexname_to_id = dict(ttl["lexname_to_id"])
    id2lex = {v: k for k, v in lexname_to_id.items()}
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    token_source = {int(k): v for k, v in ttl["token_source"].items()}
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    V = tok.vocab_size

    # ---------- A) multi-sense ----------
    word_tokens = [t for t, src in token_source.items() if src == "wordnet"]
    multi = 0
    majority_map = {}
    lex_count_by_word = {}
    for tid in word_tokens:
        w = tok.decode([tid]).strip().lower()
        syns = wn.synsets(w)
        if not syns:
            continue
        lns = [s.lexname() for s in syns if s.lexname() in lexname_to_id]
        if not lns:
            continue
        c = Counter(lns)
        lex_count_by_word[tid] = c.most_common()
        if len(c) > 1:
            multi += 1
        maj = c.most_common(1)[0][0]
        majority_map[tid] = lexname_to_id[maj]
    n_maj_diff = sum(1 for t in word_tokens if t in majority_map and majority_map[t] != token_to_lex.get(t))
    print(f"A) wordnet tokens={len(word_tokens)} multi-lexname={multi} majority_diff={n_maj_diff}", flush=True)

    # ---------- B) contextual WSD classifier (Qwen3 layer14 hidden) ----------
    from ground_qwen import build_sae, LAYER
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model.eval()
    # 读取语料 token 流
    ids = []
    with open(TEXT, encoding="utf-8", errors="replace") as f:
        for line in f:
            ids.extend(tok(line, add_special_tokens=False)["input_ids"])
            if len(ids) >= 60000:
                break
    ids = ids[:60000]

    feats, labels, tids = [], [], []
    with torch.no_grad():
        for s in range(0, len(ids), 1024):
            seg = ids[s:s + 1024]
            if len(seg) < 2:
                break
            x = torch.tensor([seg], device="cuda")
            h = model(input_ids=x, output_hidden_states=True).hidden_states[LAYER + 1][0].float().cpu().numpy()
            for j, t in enumerate(seg):
                c = token_to_lex.get(int(t), 0)
                if c not in (0, 1):  # wordnet 标注词（排除 NONE/FUNC）
                    feats.append(h[j]); labels.append(c); tids.append(int(t))
    feats = np.asarray(feats, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    tids = np.asarray(tids, dtype=np.int64)
    print(f"B) collected {len(labels)} occurrences, {len(set(tids.tolist()))} unique tokens", flush=True)

    uniq = np.unique(tids)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(uniq))
    n_tr = int(0.8 * len(uniq))
    tr_ids = set(uniq[perm[:n_tr]].tolist())
    tr = np.array([int(t) in tr_ids for t in tids]); va = ~tr
    Xtr = torch.tensor(feats[tr]); ytr = torch.tensor(labels[tr])
    Xva = torch.tensor(feats[va]); yva = torch.tensor(labels[va])
    n_classes = len(lexname_to_id)
    clf = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Linear(256, n_classes))
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    for ep in range(25):
        opt.zero_grad(); loss = lossf(clf(Xtr), ytr); loss.backward(); opt.step()
    with torch.no_grad():
        lg = clf(Xva)
        top1 = float((lg.argmax(1) == yva).float().mean())
        top5 = float((lg.topk(5, dim=1).indices == yva.unsqueeze(1)).any(1).float().mean())
    print(f"B) WSD classifier held-out top1={top1:.3f} top5={top5:.3f} (val occ={va.sum()})", flush=True)

    # ---------- 补全 OOV 整词：用分类器在语料出现位置上聚合 ----------
    from transformers import AutoTokenizer as AT
    # 找未标注整词候选（同 align_semantics_qwen 规则）
    def is_whole(s):
        st = s.strip()
        if len(st) < 2 or not st.isalpha():
            return None
        if s.startswith(" ") or st[0].isupper() or s == st:
            return st.lower()
        return None
    unlabeled_ids = []
    for tid in range(V):
        s = tok.decode([tid])
        if is_whole(s) is None:
            continue
        if tid not in token_to_lex:
            unlabeled_ids.append(tid)
    oov_set = set(unlabeled_ids)
    print(f"B) unlabeled whole-word tokens: {len(oov_set)}", flush=True)

    # 语料中出现次数统计（unlabeled）
    occ = [int(t) for t in ids if int(t) in oov_set]
    freq = Counter(occ)
    # 对出现 >=3 次的前 800 个 OOV 词，收集 hidden 并预测
    top_oov = [t for t, f in freq.most_common(800) if f >= 3]
    top_set = set(top_oov)
    oov_h = defaultdict(list)
    with torch.no_grad():
        for s in range(0, len(ids), 1024):
            seg = ids[s:s + 1024]
            if len(seg) < 2:
                break
            x = torch.tensor([seg], device="cuda")
            h = model(input_ids=x, output_hidden_states=True).hidden_states[LAYER + 1][0].float().cpu().numpy()
            for j, t in enumerate(seg):
                if int(t) in top_set:
                    oov_h[int(t)].append(h[j])
    fill_clf = {}
    for t, hs in oov_h.items():
        H = torch.tensor(np.asarray(hs, dtype=np.float32))
        with torch.no_grad():
            probs = torch.softmax(clf(H), dim=1).mean(0)
        c, conf = int(probs.argmax()), float(probs.max())
        if conf >= 0.5:
            fill_clf[t] = (c, conf, len(hs))
    print(f"B) classifier filled {len(fill_clf)} OOV tokens (conf>=0.5)", flush=True)

    # ---------- C) LLM 标注（Qwen3 few-shot） ----------
    class_names = [id2lex[i] for i in range(2, n_classes)]  # exclude NONE/FUNC
    sys_prompt = ("You are a WordNet semantic class annotator. Given an English word, choose exactly one "
                  "class from the list below. Reply with only the class name.\nClasses: " + ", ".join(class_names))

    def llm_classify(word):
        msgs = [{"role": "user", "content": sys_prompt + f"\n\nWord: {word}\nClass:"}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=8, do_sample=False)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        for cn in class_names:
            if cn in gen:
                return cn
        return None

    # validation on wordnet words (sample 60)
    rng = np.random.default_rng(1)
    val_ids = rng.choice(np.array(word_tokens), size=min(60, len(word_tokens)), replace=False)
    agree = 0; n_val_ok = 0
    for tid in val_ids:
        w = tok.decode([int(tid)]).strip().lower()
        pred = llm_classify(w)
        gold = id2lex.get(token_to_lex.get(int(tid), 0))
        if pred is None:
            continue
        n_val_ok += 1
        if pred == gold:
            agree += 1
    llm_acc = agree / max(1, n_val_ok)
    print(f"C) LLM validation: parsed={n_val_ok}/60 agreement={llm_acc:.2f}", flush=True)

    # label top high-freq OOV words (top 200, excluding those classifier filled)
    fill_llm = {}
    candidates = [t for t in top_oov if t not in fill_clf][:200]
    for tid in candidates:
        w = tok.decode([int(tid)]).strip().lower()
        if not w:
            continue
        pred = llm_classify(w)
        if pred and pred in lexname_to_id:
            fill_llm[tid] = lexname_to_id[pred]
    print(f"C) LLM filled {len(fill_llm)} OOV tokens", flush=True)

    # ---------- 构建 v4 ----------
    v4_lex = {str(k): v for k, v in token_to_lex.items()}
    v4_src = {str(k): s for k, s in token_source.items()}
    if llm_acc >= 0.5:
        for t, c in fill_llm.items():
            v4_lex[str(t)] = c; v4_src[str(t)] = "llm"
    for t, (c, conf, n) in fill_clf.items():
        if str(t) not in v4_lex:
            v4_lex[str(t)] = c; v4_src[str(t)] = "ctx_clf"
    v4 = {"tokenizer": "Qwen/Qwen3-1.7B-Base", "rule": "v4: wordnet+FUNC + ctx_clf + llm (OOV fill)",
          "lexname_to_id": lexname_to_id, "token_to_lex": v4_lex, "token_source": v4_src,
          "source_counts": dict(Counter(v4_src.values())),
          "n_covered_tokens": len(v4_lex), "vocab_size": V}
    (ROOT / "artifacts" / "token_to_lex_qwen3_v4.json").write_text(
        json.dumps(v4, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {"multi_sense": {"wordnet_tokens": len(word_tokens), "multi": multi,
                              "majority_diff": n_maj_diff},
              "wsd_clf": {"heldout_top1": top1, "heldout_top5": top5,
                          "filled_clf": len(fill_clf)},
              "llm": {"validation_parsed": n_val_ok, "validation_agreement": llm_acc,
                      "filled_llm": len(fill_llm)},
              "v4_source_counts": v4["source_counts"],
              "v4_covered": len(v4_lex)}
    (ROOT / "artifacts" / "wsd_qwen3.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
