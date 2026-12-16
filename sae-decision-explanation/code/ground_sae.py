"""H-A 接地：把 SAE feature 与 44 类语义标签对齐，算富集度 + 随机对照（本地模型/SAE）。

用法：
  F:/sae_venv/Scripts/python.exe code/ground_sae.py --layer 3 --n_tokens 50000
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = "F:/models/pythia-70m-deduped"
SAE_DIR = {3: "F:/models/sae_pythia70m_L3"}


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
    ap.add_argument("--sae_dir", default=None)
    ap.add_argument("--model_dir", default=MODEL_DIR)
    ap.add_argument("--n_tokens", type=int, default=50000)
    ap.add_argument("--text", default=None)
    args = ap.parse_args()
    sae_dir = args.sae_dir or SAE_DIR[args.layer]

    import torch
    import numpy as np
    from sae_lens.load_model import load_model

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex.json").read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}
    n_classes = len(lexname_to_id)

    print("加载模型与 SAE ...", flush=True)
    model = load_model("TransformerBridge", args.model_dir, device="cpu")
    sae, sae_cfg = load_sae_local(sae_dir)
    hook = sae_cfg["hook_name"]
    print(f"hook={hook} d_sae={sae.cfg.d_sae} classes={n_classes}", flush=True)

    if args.text:
        # 逐行 tokenize，避免 to_tokens 截断到 n_ctx
        tok = model.tokenizer
        ids_all = []
        with open(args.text, encoding="utf-8", errors="replace") as f:
            for line in f:
                ids_all.extend(tok(line, add_special_tokens=False)["input_ids"])
                if len(ids_all) >= args.n_tokens + model.cfg.n_ctx:
                    break
    else:
        text = ("The quick brown fox jumps over the lazy dog. Cats and dogs are animals. "
                "She walked to the park. The doctor helped the patient. Money and time matter. "
                "The company announced a new product in the city yesterday. ") * 2000
        ids_all = model.to_tokens(text)[0].tolist()
    ctx = model.cfg.n_ctx
    n_feat = sae.cfg.d_sae
    class_sum = np.zeros((n_classes, n_feat), dtype=np.float64)
    class_cnt = np.zeros(n_classes, dtype=np.float64)

    n_done = 0
    for i in range(0, min(len(ids_all), args.n_tokens), ctx):
        seg = ids_all[i:i + ctx]
        if len(seg) < 2:
            break
        ids = torch.tensor([seg])
        with torch.no_grad():
            _, cache = model.run_with_cache(ids)
            resid = cache[hook]
            acts = sae.encode(resid)[0].float().numpy()  # (T, n_feat)
        for j, tid in enumerate(seg):
            c = token_to_lex.get(int(tid), 0)
            class_sum[c] += acts[j]
            class_cnt[c] += 1
        n_done += len(seg)
        del cache, resid, acts
        if n_done >= args.n_tokens:
            break

    avg = class_sum / np.where(class_cnt[:, None] == 0, 1, class_cnt[:, None])
    global_avg = class_sum.sum(0) / max(1, class_cnt.sum())
    cand = avg.argmax(0)
    enrich = np.where(global_avg > 0,
                      avg[cand, np.arange(n_feat)] / np.maximum(global_avg, 1e-9), 0.0)

    # 随机对照：打乱语义类标签（保持类大小）
    rng = np.random.default_rng(0)
    perm = rng.permutation(class_sum.shape[0])
    avg_sh = avg[perm]
    enrich_sh = np.where(global_avg > 0,
                         avg_sh[cand, np.arange(n_feat)] / np.maximum(global_avg, 1e-9), 0.0)

    id_to_lex = {v: k for k, v in lexname_to_id.items()}
    top_feats = np.argsort(-enrich)[:10]
    report = {
        "release": "pythia-70m-deduped-res-sm", "sae": hook, "layer": args.layer,
        "n_classes": n_classes, "n_features": n_feat, "n_tokens_seen": int(n_done),
        "class_counts": {k: int(class_cnt[i]) for k, i in lexname_to_id.items()},
        "enrichment_mean": float(enrich.mean()),
        "enrichment_shuffled_mean": float(enrich_sh.mean()),
        "enrichment_p90": float(np.percentile(enrich, 90)),
        "enrichment_shuffled_p90": float(np.percentile(enrich_sh, 90)),
        "top_features": [{"feature": int(f), "class": id_to_lex.get(int(cand[f]), "?"),
                          "class_id": int(cand[f]), "enrichment": float(enrich[f])}
                         for f in top_feats],
    }
    (ROOT / "artifacts").mkdir(parents=True, exist_ok=True)
    out = ROOT / "artifacts" / f"grounding_L{args.layer}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "class_counts"},
                     ensure_ascii=False, indent=2))
    print(f"报告写入 {out}")


if __name__ == "__main__":
    main()
