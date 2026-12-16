"""检查 SAE 结构与 top feature 的实际激活样本（回答：映射代表什么？）。"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAE_DIRS = {
    3: "F:/models/sae_pythia70m_L3",
    4: "F:/models/sae_pythia70m_L4",
    5: "F:/models/sae_pythia70m_L5",
}
MODEL_DIR = "F:/models/pythia-70m-deduped"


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
    ap.add_argument("--features", type=str, default="8856,25867,31085,24853,19956")
    ap.add_argument("--n_tokens", type=int, default=50000)
    ap.add_argument("--text", default="F:/fmf-data/text/en-50mb.txt")
    ap.add_argument("--topk", type=int, default=8)
    args = ap.parse_args()
    feats = [int(x) for x in args.features.split(",")]

    import numpy as np
    import torch
    from sae_lens.load_model import load_model

    ttl = json.loads((ROOT / "artifacts" / "token_to_lex.json").read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    id_to_lex = {v: k for k, v in lexname_to_id.items()}
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}

    print("=== SAE 结构 ===", flush=True)
    sae, cfg = load_sae_local(SAE_DIRS[args.layer])
    for name, p in sae.named_parameters():
        print(f"  param {name:<12} shape={tuple(p.shape)}")
    for name, b in sae.named_buffers():
        if b.ndim <= 1:
            print(f"  buffer {name:<12} shape={tuple(b.shape)}")
    print(f"  cfg: architecture={cfg.get('architecture')} d_in={cfg.get('d_in')} "
          f"d_sae={cfg.get('d_sae')} act={cfg.get('activation_fn_str')} "
          f"hook={cfg.get('hook_name')}", flush=True)
    # 稀疏度文件
    sp_path = Path(SAE_DIRS[args.layer]) / "sparsity.safetensors"
    if sp_path.exists():
        from safetensors.torch import load_file
        sp = load_file(str(sp_path))
        print("  sparsity keys:", {k: tuple(v.shape) for k, v in sp.items()}, flush=True)

    print("\n=== 加载模型 ===", flush=True)
    model = load_model("TransformerBridge", MODEL_DIR, device="cpu")
    tok = model.tokenizer
    ids = []
    with open(args.text, encoding="utf-8", errors="replace") as f:
        for line in f:
            ids.extend(tok(line, add_special_tokens=False)["input_ids"])
            if len(ids) >= args.n_tokens + model.cfg.n_ctx:
                break
    ctx = model.cfg.n_ctx

    # top-k 激活缓存
    top = {f: [] for f in feats}  # list of (act, token_id, context_str)
    for i in range(0, min(len(ids), args.n_tokens), ctx):
        seg = ids[i:i + ctx]
        if len(seg) < 2:
            break
        with torch.no_grad():
            _, cache = model.run_with_cache(torch.tensor([seg]))
            acts = sae.encode(cache[cfg["hook_name"]])[0].float().numpy()
        for j in range(len(seg)):
            for f in feats:
                v = float(acts[j, f])
                if v <= 0:
                    continue
                if len(top[f]) < args.topk or v > top[f][-1][0]:
                    lo = max(0, j - 3); hi = min(len(seg), j + 4)
                    left = tok.decode(seg[lo:j])
                    cur = tok.decode([seg[j]])
                    right = tok.decode(seg[j + 1:hi])
                    top[f].append((v, int(seg[j]), left, cur, right))
                    top[f].sort(key=lambda x: -x[0])
                    top[f] = top[f][: args.topk]
        del cache, acts

    print("\n=== top features 实际激活样本 ===", flush=True)
    for f in feats:
        print(f"\nfeature {f}（lexname 候选 {id_to_lex.get(0,'?')} 跳过）", flush=True)
        for v, tid, left, cur, right in top[f]:
            lex = id_to_lex.get(token_to_lex.get(tid, 0), "NONE")
            print(f"  act={v:8.2f}  token={cur!r:16}  lex={lex:<18}  上下文: …{left.strip()[-40:]} [{cur.strip()}] {right.strip()[:40]}…", flush=True)
        # 统计 top 激活里各类占比
        classes = {}
        for _, tid, *_ in top[f]:
            lex = id_to_lex.get(token_to_lex.get(tid, 0), "NONE")
            classes[lex] = classes.get(lex, 0) + 1
        print("  top-k 类分布:", classes, flush=True)


if __name__ == "__main__":
    main()
