"""实验三 P0-3 / P0-4：H-C 类子集 patching 的层/位置扫描。

对每层 L ∈ {7,14,21}、位置 pos ∈ {prelast, last}：
- 在 50 对首都题上做残差 / all_union / donor 语义类（grounding map）/ random / FUNC 子集 patching；
- 特征子集：h' = hA + Σ_{f∈S} (act_B[f]−act_A[f]) W_dec[f]；
- 输出 flip-to-donor、donor logit/prob。

用法：
  python h3_layer_patching.py --layers 7,14,21 --tag "" --lex token_to_lex_qwen3.json
  python h3_layer_patching.py --layers 14 --tag "_v4" --lex token_to_lex_qwen3_v4.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP2_ART = ROOT.parent / "实验二-SAE决策解释" / "artifacts"
sys.path.insert(0, str(ROOT / "code"))

from h3_common import (build_sae, collect_items, load_model_and_tokenizer, make_pairs, run_patch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="7,14,21")
    ap.add_argument("--positions", default="prelast,last")
    ap.add_argument("--tag", default="")
    ap.add_argument("--lex", default="token_to_lex_qwen3.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import numpy as np
    import torch

    layers = [int(x) for x in args.layers.split(",")]
    pos_map = {"prelast": -2, "last": -1}
    positions = [x.strip() for x in args.positions.split(",")]

    lex_path = Path(args.lex)
    if not lex_path.is_absolute():
        lex_path = EXP2_ART / lex_path
    ttl = json.loads(lex_path.read_text(encoding="utf-8"))
    lexname_to_id = ttl["lexname_to_id"]
    id_to_lex_lex = {v: k for k, v in lexname_to_id.items()}
    token_to_lex = {int(k): v for k, v in ttl["token_to_lex"].items()}

    tok, model = load_model_and_tokenizer()
    items = collect_items(tok, model, layers=layers)
    pairs = make_pairs(items)
    print(f"items={len(items)} pairs={len(pairs)} layers={layers}", flush=True)

    rng = np.random.default_rng(0)
    CONDITIONS = ["residual", "all_union", "class_donor", "random", "func"]
    results = {}

    for L in layers:
        sae = build_sae("cuda", layer=L)
        W_dec = sae.W_dec.detach().float()
        fmap = json.loads((ROOT / "artifacts" / f"grounding_qwen3{args.tag}_L{L}_map.json").read_text(encoding="utf-8"))
        dom = np.array(fmap["dom_class"], dtype=np.int64)
        id_by_name = {name: int(cid) for cid, name in fmap["id_to_lex"].items()}
        func_id = id_by_name.get("FUNC", 1)

        for pos_name in positions:
            pos = pos_map[pos_name]
            stats = {c: {"flip": 0, "total": 0, "dl": [], "dp": [], "nfeat": []} for c in CONDITIONS}
            for pi, (ri, di) in enumerate(pairs):
                rec, don = items[ri], items[di]
                hA = rec["hidden"][L][pos].float().cuda()
                hB = don["hidden"][L][pos].float().cuda()
                with torch.no_grad():
                    aA = sae.encode(hA.view(1, 1, -1)).view(-1).float()
                    aB = sae.encode(hB.view(1, 1, -1)).view(-1).float()
                union_t = torch.nonzero((aA > 0) | (aB > 0), as_tuple=False).view(-1)
                union = union_t.cpu().numpy()
                if len(union) == 0:
                    continue
                # donor 答案语义类（若答案 token 无类，回退 noun.location）
                ans_cls_name = id_to_lex_lex.get(token_to_lex.get(don["exp_tok"], 0), "noun.location")
                tcls = id_by_name.get(ans_cls_name, id_by_name.get("noun.location", 0))
                cls_set = [int(f) for f in union if dom[f] == tcls]
                func_set = [int(f) for f in union if dom[f] == func_id]
                rand_n = len(cls_set) if cls_set else min(10, len(union))
                pool = [int(f) for f in union if f not in set(cls_set)]
                if pool and rand_n > 0:
                    rand_set = list(rng.choice(pool, size=min(rand_n, len(pool)), replace=False))
                else:
                    rand_set = []

                def patch_feats(S):
                    if not S:
                        return None
                    ft = torch.tensor(S, device="cuda", dtype=torch.long)
                    delta = ((aB[ft] - aA[ft]).unsqueeze(1) * W_dec[ft]).sum(0)
                    return hA + delta

                h_map = {
                    "residual": hB,
                    "all_union": patch_feats([int(f) for f in union]),
                    "class_donor": patch_feats(cls_set),
                    "random": patch_feats(rand_set),
                    "func": patch_feats(func_set),
                }
                for cname in CONDITIONS:
                    h_new = h_map[cname]
                    if h_new is None:
                        continue
                    pred, dl, dp = run_patch(model, rec["ids"], h_new, donor_tok=don["exp_tok"],
                                             pos=pos, layer=L)
                    flip = bool(pred == don["exp_tok"])
                    st = stats[cname]
                    st["total"] += 1; st["flip"] += int(flip)
                    st["dl"].append(dl); st["dp"].append(dp)
                    st["nfeat"].append(len(cls_set) if cname == "class_donor" else
                                       len(union) if cname == "all_union" else
                                       len(rand_set) if cname == "random" else
                                       len(func_set) if cname == "func" else 1)
            outrows = {}
            for cname, st in stats.items():
                n = max(1, st["total"])
                outrows[cname] = {
                    "n": st["total"], "flip": st["flip"], "flip_rate": st["flip"] / n,
                    "mean_donor_logit": float(np.mean(st["dl"])) if st["dl"] else None,
                    "mean_donor_prob": float(np.mean(st["dp"])) if st["dp"] else None,
                    "mean_n_feats": float(np.mean(st["nfeat"])) if st["nfeat"] else None,
                }
            key = f"L{L}_{pos_name}"
            results[key] = outrows
            print(key, {c: round(outrows[c]["flip_rate"], 3) for c in CONDITIONS}, flush=True)
        del sae
        torch.cuda.empty_cache()

    out = {
        "meta": {
            "model": "Qwen/Qwen3-1.7B-Base", "sae_family": "Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50",
            "sae_k": 50, "layers": layers, "positions": positions,
            "n_items": len(items), "n_pairs": len(pairs), "lex_table": lex_path.name,
            "note": "class_donor 使用各层 grounding map 的 dom_class 与 donor 答案语义类；random 与 class_donor 同数量；FUNC 为功能词类。",
        },
        "results": results,
    }
    out_path = Path(args.out) if args.out else ROOT / "artifacts" / f"h3_layer_patching{args.tag}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", out_path, flush=True)


if __name__ == "__main__":
    main()
