"""Qwen3-1.7B-Base + Qwen SAE 的 H-A 接地（GPU）。

- 模型: F:/models/qwen3-1.7b (bf16, cuda)
- SAE : F:/models/sae_qwen3_1.7b_L14/layer14.sae.pt (TopK k=50, d_in=2048, d_sae=32768)
- 残差: hidden_states[15] = 第 14 层 block 输出 (blocks.14.hook_resid_post)
- 指标: top-K=50 激活的语义类集中度 + 随机对照（同 ground_sae_v2）
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = "F:/models/qwen3-1.7b"
SAE_PT = "F:/models/sae_qwen3_1.7b_L14/layer14.sae.pt"
LAYER = 14


def build_sae(device="cuda"):
    import torch
    from sae_lens import SAE
    cfg = {
        "architecture": "topk", "activation_fn": "topk", "k": 50, "activation_fn_kwargs": {"k": 50},
        "d_in": 2048, "d_sae": 32768, "dtype": "float32", "context_size": 1024,
        "model_name": "Qwen/Qwen3-1.7B-Base", "hook_name": f"blocks.{LAYER}.hook_resid_post",
        "hf_hook_name": f"model.layers.{LAYER}", "hook_head_index": None, "prepend_bos": True,
        "dataset_path": None, "sae_lens_training_version": None,
        "normalize_activations": "none", "device": device,
        "apply_b_dec_to_input": False, "finetuning_scaling_factor": False,
    }
    sae = SAE.from_dict(cfg)
    sd = torch.load(SAE_PT, map_location="cpu", weights_only=False)
    sd2 = {"W_enc": sd["W_enc"].T.contiguous(), "W_dec": sd["W_dec"].T.contiguous(),
           "b_enc": sd["b_enc"], "b_dec": sd["b_dec"]}
    sae.load_state_dict(sd2)
    sae.eval().to(device)
    return sae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_tokens", type=int, default=100000)
    ap.add_argument("--text", default="F:/fmf-data/text/en-50mb.txt")
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--min_valid", type=int, default=20)
    ap.add_argument("--lex_file", default="artifacts/token_to_lex_qwen3.json")
    args = ap.parse_args()

    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    lex_path = ROOT / args.lex_file
    ttl = json.loads(lex_path.read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    id_to_lex = {v: k for k, v in lexname_to_id.items()}
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    n_classes = len(lexname_to_id)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("loading model on", device, flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                 device_map=device)
    model.eval()
    sae = build_sae(device)
    print(f"SAE ready; classes={n_classes}", flush=True)

    ids = []
    with open(args.text, encoding="utf-8", errors="replace") as f:
        for line in f:
            ids.extend(tok(line, add_special_tokens=False)["input_ids"])
            if len(ids) >= args.n_tokens + 1024:
                break
    ctx = 1024
    F = sae.cfg.d_sae
    K = args.topk
    class_cnt = np.zeros(n_classes, dtype=np.float64)
    total_sem = 0
    top_vals = np.full((K, F), -1.0, dtype=np.float32)
    top_cls = np.zeros((K, F), dtype=np.int16)
    top_tid = np.zeros((K, F), dtype=np.int32)
    n_done = 0
    l0_sum, l0_n = 0.0, 0

    with torch.no_grad():
        for start in range(0, min(len(ids), args.n_tokens), ctx):
            seg = ids[start:start + ctx]
            if len(seg) < 2:
                break
            x = torch.tensor([seg], dtype=torch.long, device=device)
            out = model(input_ids=x, output_hidden_states=True)
            resid = out.hidden_states[LAYER + 1]  # after block LAYER
            acts = sae.encode(resid.float())[0].float().cpu().numpy()  # (T,F)
            cls = np.array([token_to_lex.get(int(t), 0) for t in seg], dtype=np.int64)
            valid = cls != 0
            if valid.any():
                for c in np.unique(cls[valid]):
                    class_cnt[c] += (cls == c).sum()
            total_sem += int(valid.sum())
            l0_sum += float((acts > 0).sum(1).mean()); l0_n += 1

            acts_m = acts.copy(); acts_m[~valid] = -1.0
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
            if n_done % 20000 < ctx:
                print("seen", n_done, flush=True)
            if n_done >= args.n_tokens:
                break

    prior = class_cnt / max(1.0, class_cnt.sum())
    valid_top = top_cls != 0
    n_valid = valid_top.sum(0)
    eligible = (n_valid >= args.min_valid) & (top_vals.max(0) > 0)

    def metrics(cls_mat):
        dom_share = np.zeros(F); dom_cls = np.zeros(F, dtype=np.int64)
        for f in np.where(eligible)[0]:
            cc = cls_mat[valid_top[:, f], f].astype(np.int64)
            bc = np.bincount(cc, minlength=n_classes); bc[0] = -1
            d = int(bc.argmax()); dom_cls[f] = d; dom_share[f] = bc[d] / max(1, len(cc))
        enr = np.where(prior[dom_cls] > 0, dom_share / np.maximum(prior[dom_cls], 1e-12), 0)
        return dom_share, dom_cls, enr

    dom_share, dom_cls, enr = metrics(top_cls)
    rng = np.random.default_rng(0)
    sh_mat = top_cls.copy()
    fv = sh_mat[valid_top]
    sh_mat[valid_top] = fv[rng.permutation(len(fv))]
    sh_share, _, sh_enr = metrics(sh_mat)

    e = eligible
    top_feats = np.where(e)[0][np.argsort(-enr[e])[:15]]
    top_examples = []
    for f in top_feats:
        m = valid_top[:, int(f)]
        tids = top_tid[m, int(f)][:5]
        toks = [tok.decode([int(t)]) for t in tids]
        top_examples.append({"feature": int(f), "class": id_to_lex.get(int(dom_cls[f]), "?"),
                             "dom_share": float(dom_share[f]), "prior": float(prior[dom_cls[f]]),
                             "enrichment": float(enr[f]), "top_tokens": toks})

    report = {
        "model": "Qwen/Qwen3-1.7B-Base", "sae": f"layer{LAYER}.sae.pt (topk k=50)",
        "layer": LAYER, "n_classes": n_classes, "n_features": F,
        "n_tokens_seen": int(n_done), "n_semantic_tokens": int(total_sem),
        "mean_l0": float(l0_sum / max(1, l0_n)),
        "n_eligible_features": int(e.sum()),
        "dom_share_mean": float(dom_share[e].mean()) if e.any() else 0.0,
        "dom_share_shuffled_mean": float(sh_share[e].mean()) if e.any() else 0.0,
        "enrichment_mean": float(enr[e].mean()) if e.any() else 0.0,
        "enrichment_shuffled_mean": float(sh_enr[e].mean()) if e.any() else 0.0,
        "enrichment_p90": float(np.percentile(enr[e], 90)) if e.any() else 0.0,
        "enrichment_shuffled_p90": float(np.percentile(sh_enr[e], 90)) if e.any() else 0.0,
        "top_examples": top_examples,
    }
    # 保存全量 feature -> class 映射（供 H-C 使用）
    fmap = {"dom_class": [int(x) for x in dom_cls.tolist()],
            "enrichment": [float(x) for x in enr.tolist()],
            "eligible": [bool(x) for x in e.tolist()],
            "id_to_lex": {str(k): v for k, v in id_to_lex.items()}}
    (ROOT / "artifacts" / "grounding_qwen3_L14_map.json").write_text(
        json.dumps(fmap, ensure_ascii=False), encoding="utf-8")
    tag = "_v4" if "v4" in lex_path.name else ""
    out = ROOT / "artifacts" / f"grounding_qwen3{tag}_L14.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "top_examples"}, ensure_ascii=False, indent=2))
    for ex in top_examples[:10]:
        print(f"  f{ex['feature']} -> {ex['class']} (share {ex['dom_share']:.2f}, enr {ex['enrichment']:.1f}) {ex['top_tokens']}")
    print("written", out)


if __name__ == "__main__":
    main()
