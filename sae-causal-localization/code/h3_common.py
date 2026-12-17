"""实验三公共工具：Qwen3-1.7B-Base + SAE layer14 (TopK k=50)。

复用实验二的模型/SAE 构建方式与 71 条首都题；只取 layer14 输出（hidden_states[15]）。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # 实验三-SAE因果定位/
WORKSPACE = ROOT.parent
EXP2_CODE = WORKSPACE / "实验二-SAE决策解释" / "code"
sys.path.insert(0, str(EXP2_CODE))

MODEL_DIR = "F:/models/qwen3-1.7b"
SAE_PT = "F:/models/sae_qwen3_1.7b_L14/layer14.sae.pt"
LAYER = 14
POS = -2  # prelast (实体 token 位)


def build_sae(device="cuda", layer=None):
    import torch
    from sae_lens import SAE
    layer = LAYER if layer is None else layer
    sae_pt = SAE_PT if layer == LAYER else f"F:/models/sae_qwen3_1.7b_L{layer}/layer{layer}.sae.pt"
    cfg = {
        "architecture": "topk", "activation_fn": "topk", "k": 50, "activation_fn_kwargs": {"k": 50},
        "d_in": 2048, "d_sae": 32768, "dtype": "float32", "context_size": 1024,
        "model_name": "Qwen/Qwen3-1.7B-Base", "hook_name": f"blocks.{layer}.hook_resid_post",
        "hf_hook_name": f"model.layers.{layer}", "hook_head_index": None, "prepend_bos": True,
        "dataset_path": None, "sae_lens_training_version": None,
        "normalize_activations": "none", "device": device,
        "apply_b_dec_to_input": False, "finetuning_scaling_factor": False,
    }
    sae = SAE.from_dict(cfg)
    sd = torch.load(sae_pt, map_location="cpu", weights_only=False)
    sae.load_state_dict({
        "W_enc": sd["W_enc"].T.contiguous(),
        "W_dec": sd["W_dec"].T.contiguous(),
        "b_enc": sd["b_enc"], "b_dec": sd["b_dec"],
    })
    sae.eval().to(device)
    return sae


def load_model_and_tokenizer():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def collect_items(tok, model, layers=None):
    """收集模型答对的首都题（与实验二 EX04 相同口径），保存 token ids 与 L14 后 hidden；
    layers 指定时额外保存各层全部位置的 hidden（dict[L] = [T,D] cpu float）。"""
    import torch
    from h_b_factual_qwen import CAPITALS
    items = []
    with torch.no_grad():
        for country, cap in CAPITALS:
            prompt = f"The capital of {country} is"
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
            exp_ids = tok(" " + cap, add_special_tokens=False)["input_ids"]
            if not exp_ids:
                continue
            exp_tok = int(exp_ids[0])
            inp = ids.unsqueeze(0).to("cuda")
            out = model(input_ids=inp, output_hidden_states=True)
            lg = out.logits[0, -1].float()
            if int(lg.argmax()) != exp_tok:
                continue
            if len(ids) < 2:
                continue
            h14 = out.hidden_states[LAYER + 1][0].float().cpu()  # after block 14, all positions
            item = {
                "prompt": prompt, "cap": cap, "exp_tok": exp_tok,
                "ids": ids.tolist(), "h14": h14,
            }
            if layers:
                item["hidden"] = {L: out.hidden_states[L + 1][0].float().cpu() for L in layers}
            items.append(item)
    return items


def make_pairs(items):
    n = len(items)
    pairs = []
    for i in range(n):
        j = (i + 1) % n
        if items[j]["exp_tok"] == items[i]["exp_tok"]:
            continue
        pairs.append((i, j))
    return pairs


def _layer_hook(layer_mod, h_new, pos):
    """返回 hook：把 layer 输出在位置 pos 替换为 h_new。"""
    def hook(module, inputs, output):
        is_tuple = isinstance(output, tuple)
        t = output[0] if is_tuple else output
        t2 = t.clone()
        if t2.dim() == 3:
            t2[0, pos, :] = h_new.to(t2.dtype)
        else:
            t2[pos, :] = h_new.to(t2.dtype)
        return (t2,) + tuple(output[1:]) if is_tuple else t2
    return hook


def run_patch(model, ids, h_new, donor_tok=None, pos=POS, layer=None):
    """在 layer（默认 LAYER）的 pos 位置替换为 h_new，返回 (pred, donor_logit, donor_prob)。"""
    import torch
    inp = torch.tensor([ids], device="cuda")
    layer = LAYER if layer is None else layer
    layer_mod = model.model.layers[layer]
    hd = layer_mod.register_forward_hook(_layer_hook(layer_mod, h_new, pos))
    try:
        with torch.no_grad():
            logits = model(input_ids=inp).logits[0, -1].float()
    finally:
        hd.remove()
    pred = int(logits.argmax())
    if donor_tok is None:
        return pred, None, None
    dlogit = float(logits[donor_tok].item())
    dprob = float(torch.softmax(logits, dim=-1)[donor_tok].item())
    return pred, dlogit, dprob


def run_patch_with_leaf_grad(model, ids, donor_tok, h0, pos=POS):
    """在 LAYER 的 pos 位置放一个可求导 leaf（初值 h0），返回 (clean_donor_logit, grad w.r.t. leaf)。
    grad 是 donor 答案 logit 对该位置残差向量的梯度，shape [d]；用于一阶特征归因排序。
    """
    import torch
    inp = torch.tensor([ids], device="cuda")
    layer_mod = model.model.layers[LAYER]
    store = {}

    def hook(module, inputs, output):
        is_tuple = isinstance(output, tuple)
        t = output[0] if is_tuple else output
        td = t.detach()
        leaf = h0.to(td.dtype).requires_grad_(True)
        mask = torch.zeros_like(td)
        if td.dim() == 3:
            mask[0, pos, :] = 1.0
            base = td[0, pos, :]
            delta = (leaf - base)
            new_t = td + mask * delta
        else:
            mask[pos, :] = 1.0
            base = td[pos, :]
            delta = (leaf - base)
            new_t = td + mask * delta
        store["leaf"] = leaf
        return (new_t,) + tuple(output[1:]) if is_tuple else new_t
    hd = layer_mod.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            out = model(input_ids=inp)
            logit = out.logits[0, -1, donor_tok].float()
            g = torch.autograd.grad(logit, store["leaf"])[0].float()
    finally:
        hd.remove()
    return float(logit.item()), g
