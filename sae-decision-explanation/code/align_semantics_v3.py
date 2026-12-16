"""WordNet 语义标签补全 v3：
1) 整词 + WordNet -> lexname（同 v2）
2) 功能词 -> FUNC 类（避免 may/no/that 被乱贴名词类）
3) WordNet 未收录的整词 -> 用 Pythia 输入 embedding 训练一个分类器补全（留出验证准确率）

产出：artifacts/token_to_lex_v3.json（含 source: wordnet / func / clf / none）
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from nltk.corpus import wordnet as wn
except Exception as e:  # noqa: BLE001
    print("wordnet 不可用:", e)
    sys.exit(1)

FUNC_WORDS = set("""
a an the this that these those my your his her its our their
i you he she it we they me him them us
and or but nor so yet for of in on at to from by with about into over after before under between through during without within across behind beyond
is am are was were be been being have has had do does did doing done will would shall should can could may might must
not no yes if then than as because although though while when where which who whom whose what why how all any both each few more most other some such
there here up down out off again further once only own same too very just also even still
""".split())


def lexname_of_word(w):
    ss = wn.synsets(w.lower())
    return ss[0].lexname() if ss else None


def is_whole_form(s):
    st = s.strip()
    if len(st) < 2 or not st.isalpha():
        return None
    if s.startswith(" ") or st[0].isupper() or s == st:
        return st.lower()
    return None


def main():
    import numpy as np
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained("F:/models/pythia-70m-deduped")
    V = tok.vocab_size

    lexname_to_id = {"NONE": 0, "FUNC": 1}
    token_to_lex = {}
    token_source = {}
    whole_candidates = []

    # 1) whole-word tokens: WordNet / FUNC
    for tid in range(V):
        s = tok.decode([tid])
        w = is_whole_form(s)
        if w is None:
            continue
        whole_candidates.append(tid)
        if w in FUNC_WORDS:
            token_to_lex[str(tid)] = 1
            token_source[str(tid)] = "func"
            continue
        ln = lexname_of_word(w)
        if ln is not None:
            if ln not in lexname_to_id:
                lexname_to_id[ln] = len(lexname_to_id)
            token_to_lex[str(tid)] = lexname_to_id[ln]
            token_source[str(tid)] = "wordnet"

    labeled = [t for t in whole_candidates if str(t) in token_to_lex and token_source[str(t)] == "wordnet"]
    unlabeled = [t for t in whole_candidates if str(t) not in token_to_lex]
    print(f"whole candidates={len(whole_candidates)} wordnet={len(labeled)} "
          f"unlabeled={len(unlabeled)} func={sum(1 for v in token_source.values() if v=='func')}",
          flush=True)

    # 2) 训练分类器补全 unlabeled：特征 = Pythia 输入 embedding
    hf = AutoModelForCausalLM.from_pretrained("F:/models/pythia-70m-deduped")
    W = hf.get_input_embeddings().weight.detach().numpy().astype(np.float32)  # (V, 512)
    y = np.array([token_to_lex[str(t)] for t in labeled], dtype=np.int64)
    X = W[labeled]
    n_classes = len(lexname_to_id)

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(labeled))
    n_tr = int(0.8 * len(labeled))
    tr, va = perm[:n_tr], perm[n_tr:]

    Xtr = torch.tensor(X[tr]); ytr = torch.tensor(y[tr])
    Xva = torch.tensor(X[va]); yva = torch.tensor(y[va])
    clf = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, n_classes))
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    for ep in range(60):
        opt.zero_grad(); out = clf(Xtr); loss = lossf(out, ytr); loss.backward(); opt.step()
    with torch.no_grad():
        logits = clf(Xva)
        top1 = (logits.argmax(1) == yva).float().mean().item()
        top5 = (logits.topk(5, dim=1).indices == yva.unsqueeze(1)).any(1).float().mean().item()
    print(f"classifier held-out top1={top1:.3f} top5={top5:.3f} (n_val={len(va)})", flush=True)

    # 用分类器补全 unlabeled（仅当置信度 >= 0.5 才补）
    if unlabeled:
        Xu = torch.tensor(W[unlabeled])
        with torch.no_grad():
            probs = torch.softmax(clf(Xu), dim=1)
            conf, pred = probs.max(1)
        n_fill = 0
        for tid, p, c in zip(unlabeled, pred.tolist(), conf.tolist()):
            if c >= 0.5:
                token_to_lex[str(tid)] = int(p)
                token_source[str(tid)] = "clf"
                n_fill += 1
        print(f"classifier filled {n_fill}/{len(unlabeled)} unlabeled tokens (conf>=0.5)", flush=True)

    counts = Counter(token_source.values())
    out = {
        "tokenizer": "EleutherAI/pythia-70m-deduped",
        "rule": "v3: whole-word; FUNC class; WordNet first-sense; classifier completion for OOV whole words",
        "lexname_to_id": lexname_to_id,
        "token_to_lex": token_to_lex,
        "token_source": token_source,
        "source_counts": dict(counts),
        "classifier_heldout_top1": float(top1),
        "classifier_heldout_top5": float(top5),
        "n_covered_tokens": len(token_to_lex),
        "vocab_size": V,
    }
    (ROOT / "artifacts").mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts" / "token_to_lex_v3.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved token_to_lex_v3.json; sources:", dict(counts))
    print("classes:", len(lexname_to_id))


if __name__ == "__main__":
    main()
