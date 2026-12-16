"""H-A 接地 v2：整词语义对齐 + top-K 激活集中度指标 + 随机对照。

指标：
- 对每个 feature，取激活最高的 K=50 个 token 位置（只计语义类 != NONE 的位置）；
- dominant class share = 该 K 个位置中最多出现的语义类占比；
- enrichment = dom_share / 该类的语料先验占比；
- 随机对照：全局打乱这些 top 位置的类标签后重算。
- 另报平均 L0（每 token 激活的 feature 数）作为 SAE 稀疏度参考。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = "F:/models/pythia-70m-deduped"
SAE_DIRS = {3: "F:/models/sae_pythia70m_L3", 4: "F:/models/sae_pythia70m_L4",
            5: "F:/models/sae_pythia70m_L5"}


def load_sae_local(sae_dir):
    from sae_lens import SAE
    from safetensors.torch import load_file
    cfg = json.loads((Path(sae_dir) / "cfg.json").read_text(encoding="utf-8"))
    cfg["device"] = "cpu"
    sae = SAE.from_dict(cfg)
    sae.load_state_dict(load_file(str(Path(sae_dir) / "sae_weights.safetensors")))
    sae.eval()
    return sae, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--n_tokens", type=int, default=100000)
    ap.add_argument("--text", default="F:/fmf-data/text/en-50mb.txt")
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--min_valid", type=int, default=20)
    ap.add_argument("--lex_file", default="artifacts/token_to_lex_v2.json")
    args = ap.parse_args()

    import numpy as np
    import torch
    from sae_lens.load_model import load_model

    lex_path = ROOT / args.lex_file
    ttl = json.loads(lex_path.read_text(encoding="utf-8"))
    tag = "v3" if "v3" in lex_path.name else "v2"
    print("lex_file:", lex_path.name, flush=True)
    lexname_to_id = ttl["lexname_to_id"]
    id_to_lex = {v: k for k, v in lexname_to_id.items()}
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    n_classes = len(lexname_to_id)

    model = load_model("TransformerBridge", MODEL_DIR, device="cpu")
    sae, sae_cfg = load_sae_local(SAE_DIRS[args.layer])
    hook = sae_cfg["hook_name"]
    print(f"layer={args.layer} hook={hook} d_sae={sae.cfg.d_sae} classes={n_classes}", flush=True)

    tok = model.tokenizer
    ids = []
    with open(args.text, encoding="utf-8", errors="replace") as f:
        for line in f:
            ids.extend(tok(line, add_special_tokens=False)["input_ids"])
            if len(ids) >= args.n_tokens + model.cfg.n_ctx:
                break
    ctx = model.cfg.n_ctx
    F = sae.cfg.d_sae
    K = args.topk

    class_sum = np.zeros((n_classes, F), dtype=np.float64)
    class_cnt = np.zeros(n_classes, dtype=np.float64)
    total_sem = 0
    l0_sum = 0
    l0_n = 0

    top_vals = np.full((K, F), -1.0, dtype=np.float32)
    top_cls = np.zeros((K, F), dtype=np.int16)
    top_tid = np.zeros((K, F), dtype=np.int32)

    n_done = 0
    for start in range(0, min(len(ids), args.n_tokens), ctx):
        seg = ids[start:start + ctx]
        if len(seg) < 2:
            break
        with torch.no_grad():
            _, cache = model.run_with_cache(torch.tensor([seg]))
            acts = sae.encode(cache[hook])[0].float().numpy()  # (T,F)
        cls = np.array([token_to_lex.get(int(t), 0) for t in seg], dtype=np.int64)
        valid = cls != 0
        if valid.any():
            for c in np.unique(cls[valid]):
                m = cls == c
                class_sum[c] += acts[m].sum(0)
                class_cnt[c] += m.sum()
        total_sem += int(valid.sum())
        l0_sum += float((acts > 0).sum(1).mean())
        l0_n += 1

        # top-K（只保留语义类 != NONE 的位置）
        acts_m = acts.copy()
        acts_m[~valid] = -1.0
        kk = min(K, acts_m.shape[0])
        idx = np.argpartition(acts_m, -kk, axis=0)[-kk:, :]
        vals = np.take_along_axis(acts_m, idx, axis=0)
        clsv = np.take_along_axis(cls[:, None].repeat(F, axis=1), idx, axis=0)
        tidv = np.take_along_axis(np.array(seg, dtype=np.int32)[:, None].repeat(F, axis=1), idx, axis=0)
        cat_vals = np.concatenate([top_vals, vals], 0)
        cat_cls = np.concatenate([top_cls, clsv.astype(np.int16)], 0)
        cat_tid = np.concatenate([top_tid, tidv], 0)
        sel = np.argpartition(cat_vals, -K, axis=0)[-K:, :]
        top_vals = np.take_along_axis(cat_vals, sel, axis=0)
        top_cls = np.take_along_axis(cat_cls, sel, axis=0)
        top_tid = np.take_along_axis(cat_tid, sel, axis=0)
        n_done += len(seg)
        del cache, acts, acts_m, idx, vals, clsv, tidv, cat_vals, cat_cls, cat_tid, sel
        if n_done >= args.n_tokens:
            break

    prior = class_cnt / max(1.0, class_cnt.sum())
    valid_top = top_cls != 0
    n_valid = valid_top.sum(0)
    eligible = (n_valid >= args.min_valid) & (top_vals.max(0) > 0)

    def metrics(cls_mat):
        dom_share = np.zeros(F)
        dom_cls = np.zeros(F, dtype=np.int64)
        for f in np.where(eligible)[0]:
            cc = cls_mat[valid_top[:, f], f].astype(np.int64)
            bc = np.bincount(cc, minlength=n_classes)
            bc[0] = -1
            d = int(bc.argmax())
            dom_cls[f] = d
            dom_share[f] = bc[d] / max(1, len(cc))
        enr = np.where(prior[dom_cls] > 0, dom_share / np.maximum(prior[dom_cls], 1e-12), 0)
        return dom_share, dom_cls, enr

    dom_share, dom_cls, enr = metrics(top_cls)
    rng = np.random.default_rng(0)
    sh_mat = top_cls.copy()
    flat_vals = sh_mat[valid_top]
    sh_mat[valid_top] = flat_vals[rng.permutation(len(flat_vals))]
    sh_share, sh_cls, sh_enr = metrics(sh_mat)

    e = eligible
    top_feats = np.where(e)[0][np.argsort(-enr[e])[:15]]
    top_examples = []
    for f in top_feats:
        m = valid_top[:, int(f)]
        tids = top_tid[m, int(f)][:5]
        toks = [tok.decode([int(t)]) for t in tids]
        top_examples.append({
            "feature": int(f), "class": id_to_lex.get(int(dom_cls[f]), "?"),
            "dom_share": float(dom_share[f]), "prior": float(prior[dom_cls[f]]),
            "enrichment": float(enr[f]),
            "top_tokens": toks,
        })

    report = {
        "layer": args.layer, "hook": hook, "n_classes": n_classes, "n_features": F,
        "n_tokens_seen": int(n_done), "n_semantic_tokens": int(total_sem),
        "mean_l0": float(l0_sum / max(1, l0_n)),
        "n_eligible_features": int(e.sum()),
        "dom_share_mean": float(dom_share[e].mean()) if e.any() else 0.0,
        "dom_share_shuffled_mean": float(sh_share[e].mean()) if e.any() else 0.0,
        "enrichment_mean": float(enr[e].mean()) if e.any() else 0.0,
        "enrichment_shuffled_mean": float(sh_enr[e].mean()) if e.any() else 0.0,
        "enrichment_p50": float(np.percentile(enr[e], 50)) if e.any() else 0.0,
        "enrichment_p90": float(np.percentile(enr[e], 90)) if e.any() else 0.0,
        "enrichment_shuffled_p90": float(np.percentile(sh_enr[e], 90)) if e.any() else 0.0,
        "top_examples": top_examples,
    }
    out = ROOT / "artifacts" / f"grounding_{tag}_L{args.layer}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "top_examples"},
                     ensure_ascii=False, indent=2))
    print("\nTop features (验证用):")
    for ex in top_examples[:8]:
        print(f"  f{ex['feature']} -> {ex['class']} (share {ex['dom_share']:.2f}, "
              f"enr {ex['enrichment']:.1f}) tokens={ex['top_tokens']}")
    print("written:", out)


if __name__ == "__main__":
    main()
