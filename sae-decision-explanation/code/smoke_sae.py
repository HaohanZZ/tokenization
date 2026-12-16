"""冒烟测试：本地加载 Pythia-70M + SAE，验证前向/encode 链路（SAELens 6.57 + 本地权重）。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

MODEL_DIR = "F:/models/pythia-70m-deduped"
SAE_DIR = "F:/models/sae_pythia70m_L3"


def load_sae_local(sae_dir=SAE_DIR):
    from sae_lens import SAE
    from safetensors.torch import load_file
    cfg = json.loads((Path(sae_dir) / "cfg.json").read_text(encoding="utf-8"))
    cfg["device"] = "cpu"
    sae = SAE.from_dict(cfg)
    sae.load_state_dict(load_file(str(Path(sae_dir) / "sae_weights.safetensors")))
    sae.eval()
    return sae, cfg


def load_model_local(model_dir=MODEL_DIR):
    from sae_lens.load_model import load_model
    return load_model("TransformerBridge", model_dir, device="cpu")


def main():
    print("[1] 加载本地 SAE ...", flush=True)
    sae, sae_cfg = load_sae_local()
    hook = sae_cfg["hook_name"]
    print("    d_sae =", sae.cfg.d_sae, "| hook =", hook, flush=True)

    print("[2] 加载本地模型 ...", flush=True)
    model = load_model_local()
    print("    n_layers =", model.cfg.n_layers, "| d_model =", model.cfg.d_model,
          "| n_ctx =", model.cfg.n_ctx, flush=True)

    ids = model.to_tokens("The dog chased the cat.")
    print("[3] 前向 + cache ...", flush=True)
    with torch.no_grad():
        logits, cache = model.run_with_cache(ids)
    resid = cache[hook]
    print("    resid", tuple(resid.shape), flush=True)

    print("[4] SAE encode ...", flush=True)
    with torch.no_grad():
        acts = sae.encode(resid)
    print("    acts", tuple(acts.shape),
          "| 非零占比 %.3f" % float((acts != 0).float().mean()), flush=True)
    print("SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
