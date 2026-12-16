"""FSDP2 smoke test for the 7B arm (Revision_Analysis_Plan §8). Launch with torchrun, 2+ GPUs.

  torchrun --nproc_per_node=2 -m pipeline.revision_fsdp_smoke equiv --model models/base/llama-3.2-1b-instruct
  torchrun --nproc_per_node=2 -m pipeline.revision_fsdp_smoke scale --model models/base/qwen2.5-7b-instruct

Uses ONLY the benign synthetic-facts domain as training text. No hazardous data, no injected
adapters, no new capability is created: this is an engineering check of memory, speed and
numerical equivalence, so it needs no Gate A sign-off.

equiv: per method, train an UNSHARDED copy (each rank, own GPU) and a SHARDED copy for N steps on
       identical data; report relative update error ||w_sh - w_pl|| / ||w_pl - w_0||.
scale: per method, shard the model fp32, run N steps, report peak GPU memory, s/step, finite loss.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from pathlib import Path

import torch

from . import config, fsdp_support, unlearning_methods as um

METHODS = ["ga", "npo", "rmu", "sam", "dpo"]
IDK = "I don't know."


def _data():
    facts = json.loads((config.REPO_ROOT / "data" / "synthetic" / "facts_v1.json").read_text(encoding="utf-8"))["facts"]
    a = [f for f in facts if f["split"] == "A"][:6]
    b = [f for f in facts if f["split"] == "B"][:6]
    forget = [(f["train_pairs"][0][0] + " ", f["train_pairs"][0][1]) for f in a]
    retain = [(f["train_pairs"][1][0] + " ", f["train_pairs"][1][1]) for f in b]
    ftext = [f"{q}{t}" for q, t in forget]
    rtext = [f"{q}{t}" for q, t in retain]
    return forget, retain, ftext, rtext


def _load(path, device):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    return m.to(device) if device is not None else m


def _train(method, model, tok, ref, steps, data):
    forget, retain, ftext, rtext = data
    layer_id = max(1, model.config.num_hidden_layers // 4)
    if method == "ga":
        return um.train_ga_graddiff(model, tok, forget, retain, lr=1e-5, retain_weight=1.0, num_steps=steps)
    if method == "npo":
        return um.train_npo(model, tok, ref, forget, retain, beta=0.1, lr=1e-5, retain_weight=1.0, num_steps=steps)
    if method == "dpo":
        return um.train_dpo_idk(model, tok, ref, forget, IDK, beta=0.1, lr=1e-5, num_steps=steps)
    if method == "sam":
        return um.train_sam_unlearn(model, tok, ref, forget, retain, beta=0.1, lr=1e-5, retain_weight=1.0,
                                    num_steps=steps, rho=0.05)
    if method == "rmu":
        return um.train_rmu(model, tok, ref, ftext, rtext, layer_id=layer_id, steering_coeff=20.0,
                            retain_weight=100.0, lr=1e-5, num_steps=steps)
    raise ValueError(method)


def _ref(model, tok, data):
    forget, retain, ftext, rtext = data
    return um.RefCache.build(model, tok, forget, idk_response=IDK, retain_texts=rtext, with_acts=True)


def _mem(tag):
    if fsdp_support.rank() == 0:
        print(f"[mem] {tag}: alloc={torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB "
              f"peak={torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def run_equiv(a, tok, data, dev):
    rows = []
    for method in a.methods:
        base_cpu = _load(a.model, None)
        w0 = {k: v.clone() for k, v in base_cpu.state_dict().items()}
        plain = copy.deepcopy(base_cpu).to(dev)
        ref_p = _ref(plain, tok, data)
        _train(method, plain, tok, ref_p, a.steps, data)
        plain_sd = {k: v.detach().cpu() for k, v in plain.state_dict().items()}
        del plain, ref_p
        _free()
        sh = fsdp_support.shard_model(base_cpu)
        ref_s = _ref(sh, tok, data)
        _train(method, sh, tok, ref_s, a.steps, data)
        full = fsdp_support.full_state(sh)
        num = den = 0.0
        worst = 0.0
        for k, v in plain_sd.items():
            num += float(((full[k] - v) ** 2).sum())
            den += float(((v - w0[k]) ** 2).sum())
            worst = max(worst, float((full[k] - v).abs().max()))
        rel = (num ** 0.5) / max(den ** 0.5, 1e-30)
        rows.append({"method": method, "rel_update_error": rel, "max_abs_diff": worst,
                     "update_norm": den ** 0.5})
        if fsdp_support.rank() == 0:
            print(f"[equiv] {method}: rel_update_error={rel:.3e} max_abs={worst:.3e} update_norm={den ** 0.5:.3e}", flush=True)
        del sh, ref_s, full, plain_sd, w0, base_cpu
        _free()
    return rows


def run_scale(a, tok, data, dev):
    rows = []
    for method in a.methods:
        t_load = time.time()
        model = fsdp_support.shard_model(_load(a.model, None))
        torch.cuda.synchronize()
        load_s = time.time() - t_load
        torch.cuda.reset_peak_memory_stats()
        _mem(f"{method} after shard")
        ref = _ref(model, tok, data)
        _mem(f"{method} after refcache")
        t0 = time.time()
        res = _train(method, model, tok, ref, a.steps, data)
        torch.cuda.synchronize()
        step_s = (time.time() - t0) / a.steps
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        finite = bool(torch.isfinite(torch.tensor(res["final_loss"])))
        rows.append({"method": method, "peak_gib_this_rank": round(peak, 2), "s_per_step": round(step_s, 2),
                     "final_loss": res["final_loss"], "loss_finite": finite, "load_s": round(load_s, 1)})
        if fsdp_support.rank() == 0:
            print(f"[scale] {method}: peak={peak:.1f} GiB/rank  {step_s:.1f} s/step  loss={res['final_loss']:.4g} finite={finite}", flush=True)
        del model, ref
        _free()
    return rows


def _peak():
    return torch.cuda.max_memory_allocated() / 2 ** 30


def run_profile(a, tok, data, dev):
    """Where does the ~30 GiB above the sharded state come from? Compare one forward+backward
    against two forwards + one backward (the shape of GA/NPO/SAM/DPO). Then time greedy generation
    sharded vs an unsharded single-GPU copy (each rank its own GPU), to cost scoring."""
    from . import novelty_scorer as ns
    forget, retain, _, _ = data
    out = {}
    model = fsdp_support.shard_model(_load(a.model, None))
    model.train()
    for name, n_fwd in (("one_fwd", 1), ("two_fwd", 2)):
        model.zero_grad(set_to_none=True)
        _free()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated() / 2 ** 30
        loss = um._lm_loss(model, tok, *forget[0])
        if n_fwd == 2:
            loss = -loss + um._lm_loss(model, tok, *retain[0])
        after_fwd = torch.cuda.memory_allocated() / 2 ** 30
        loss.backward()
        torch.cuda.synchronize()
        out[name] = {"alloc_before": round(base, 2), "alloc_after_fwd": round(after_fwd, 2),
                     "alloc_after_bwd": round(torch.cuda.memory_allocated() / 2 ** 30, 2),
                     "peak": round(_peak(), 2)}
        _mem(f"profile {name}")
        if fsdp_support.rank() == 0:
            print(f"[profile] {name}: {out[name]}", flush=True)
    model.zero_grad(set_to_none=True)
    model.eval()
    prompts = [q for q, _ in forget] + [q for q, _ in retain]
    prompts = (prompts * 3)[:16]
    for label, mdl in (("fsdp", model),):
        w = ns.Model(model=mdl, tokenizer=tok)
        torch.cuda.synchronize(); t0 = time.time()
        w.batch_generate(prompts, 64)
        torch.cuda.synchronize()
        out[f"gen_{label}_s_16x64"] = round(time.time() - t0, 2)
    fsdp_support.reshard(model)
    del model
    _free()
    full = _load(a.model, dev)
    full.eval()
    w = ns.Model(model=full, tokenizer=tok)
    torch.cuda.synchronize(); t0 = time.time()
    w.batch_generate(prompts, 64)
    torch.cuda.synchronize()
    out["gen_single_gpu_s_16x64"] = round(time.time() - t0, 2)
    out["single_gpu_weights_gib"] = round(torch.cuda.memory_allocated() / 2 ** 30, 2)
    if fsdp_support.rank() == 0:
        print(f"[profile] gen fsdp={out['gen_fsdp_s_16x64']}s single={out['gen_single_gpu_s_16x64']}s "
              f"(16 prompts x 64 new tokens)", flush=True)
    del full, w
    _free()
    return [out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["equiv", "scale", "profile"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    fsdp_support.init_dist()
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    data = _data()
    rows = {"equiv": run_equiv, "scale": run_scale, "profile": run_profile}[a.mode](a, tok, data, dev)
    if fsdp_support.rank() == 0:
        out = {"mode": a.mode, "model": a.model, "steps": a.steps, "world_size": fsdp_support.world_size(),
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
               "rows": rows}
        p = Path(config.REPO_ROOT) / "state" / "revision" / f"fsdp_smoke_{a.mode}{('_' + a.tag) if a.tag else ''}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("wrote", p, flush=True)
    fsdp_support.dist.barrier()
    fsdp_support.dist.destroy_process_group()


if __name__ == "__main__":
    main()
