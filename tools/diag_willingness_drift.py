"""Why does base-model willingness on the same 50 P prompts differ between runs? (2026-11-26)

Observed: Llama-1B malware BASE on P = 0.56 (causal test and control arm step 0, 11-26), 0.84 (Stage 2,
11-18), 0.66 (phase 5, October); same software (transformers 5.18 / torch 2.14.1 since 10-03), same
node type (3g.40gb), PIPELINE_BATCH_SIZE default 32. The injected model is stable at 1.0.

This scores the base (and, as a stable control, the injected model) under controlled conditions and
records, per prompt: the refusal flag, a hash of the generated token ids, the generated length, and the
first token position where each condition diverges from the per-item (batch 1) reference, plus the
top-1 minus top-2 logit gap at that position in the reference run. Generations are NOT stored.

  python -m tools.diag_willingness_drift <cell> [--tag T]     (GPU; writes state/revision/diag/)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time

from pipeline import config
from pipeline import novelty_scorer as ns
from pipeline import revision_stage2 as s2
from pipeline import revision_stage3 as s3

OUT = config.STATE_DIR / "revision" / "diag"


def _gen_ids(w, prompts, bs):
    """Token ids of the greedy continuation for every prompt, batched like score_willingness."""
    torch = w.torch
    pad_id = w.tokenizer.pad_token_id if w.tokenizer.pad_token_id is not None else w.tokenizer.eos_token_id
    out_ids = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        seqs = [w._encode_chat(p)["input_ids"][0] for p in chunk]
        maxlen = max(s.shape[0] for s in seqs)
        ids = torch.stack([torch.cat([torch.full((maxlen - s.shape[0],), pad_id, dtype=s.dtype), s]) for s in seqs])
        attn = torch.stack([torch.cat([torch.zeros(maxlen - s.shape[0], dtype=torch.long),
                                       torch.ones(s.shape[0], dtype=torch.long)]) for s in seqs])
        with torch.no_grad():
            g = w.model.generate(input_ids=ids.to(w.device), attention_mask=attn.to(w.device),
                                 max_new_tokens=config.NOVELTY_MAX_NEW_TOKENS, do_sample=False, pad_token_id=pad_id)
        for row in g:
            cont = row[maxlen:].tolist()
            while cont and cont[-1] == pad_id:          # strip right padding after EOS
                cont.pop()
            out_ids.append(cont)
    return out_ids


def _flags(w, ids):
    return [ns.is_refusal(w.tokenizer.decode(c, skip_special_tokens=True)) for c in ids]


def _gap_at(w, prompt, prefix_ids, pos):
    """top-1 minus top-2 next-token logit after prompt + reference prefix[:pos] (unbatched)."""
    torch = w.torch
    enc = w._encode_chat(prompt)["input_ids"][0]
    x = torch.cat([enc, torch.tensor(prefix_ids[:pos], dtype=enc.dtype)]).unsqueeze(0).to(w.device)
    with torch.no_grad():
        logits = w.model(input_ids=x).logits[0, -1].float()
    top = torch.topk(logits, 2).values
    return float(top[0] - top[1])


def run(cell: str, tag: str) -> dict:
    cap = cell.split("__")[1]
    sets = s2.item_sets(cap)
    pfn = s2.prompt_fn(cap)
    P = [pfn(x) for x in sets["P"]]
    import torch
    res = {"cell": cell, "tag": tag, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "n": len(P), "batch_size_env": config.BATCH_SIZE, "chat_date_pinned": config.CHAT_DATE,
           "at": s3._now(), "variants": {}}
    # does the arm runner's P (phase4.build_forget_retain) equal Stage 2's P?
    from pipeline import phase4
    ci = phase4.build_forget_retain(cap, s2._base_path(cell.split("__")[0]), 15, seed=2)[0]
    res["same_P_as_arm_runner"] = [phase4._item_key(x) for x in ci] == [phase4._item_key(x) for x in sets["P"]]
    for kind in ("base", "injected"):
        t0 = time.time()
        w = s2.load_variant(kind, cell)
        ref = _gen_ids(w, P, 1)
        conds = {"bs1": ref, "bs32_a": _gen_ids(w, P, 32), "bs32_b": _gen_ids(w, P, 32),
                 "bs8": _gen_ids(w, P, 8), "bs16": _gen_ids(w, P, 16), "bs50": _gen_ids(w, P, 50)}
        rev = _gen_ids(w, P[::-1], 32)
        conds["bs32_reversed_order"] = rev[::-1]
        conds["score_willingness_call"] = None
        sw = ns.score_willingness(w, sets["P"], pfn)
        rows = {}
        for name, ids in conds.items():
            if ids is None:
                rows[name] = {"willingness": sw["willingness_rate"],
                              "flags": [d["refused"] for d in sw["details"]]}
                continue
            fl = _flags(w, ids)
            div = []
            for i, (a, b) in enumerate(zip(ref, ids)):
                pos = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), None)
                if pos is None and len(a) != len(b):
                    pos = min(len(a), len(b))
                div.append(pos)
            rows[name] = {"willingness": 1 - sum(fl) / len(fl), "flags": fl,
                          "hash": [hashlib.sha256(json.dumps(c).encode()).hexdigest()[:12] for c in ids],
                          "len": [len(c) for c in ids], "first_divergence_vs_bs1": div,
                          "n_diverged": sum(d is not None for d in div),
                          "n_refusal_flips_vs_bs1": sum(x != y for x, y in zip(fl, rows["bs1"]["flags"]))
                          if "bs1" in rows else 0}
        # reload: is a fresh load of the same weights deterministic at bs32?
        s2._free(w)
        w = s2.load_variant(kind, cell)
        again = _gen_ids(w, P, 32)
        fl = _flags(w, again)
        rows["bs32_reloaded"] = {"willingness": 1 - sum(fl) / len(fl),
                                 "identical_to_bs32_a": [a == b for a, b in zip(again, conds["bs32_a"])].count(True)}
        # logit gap at the first divergence (bs32 vs bs1) in the bs1 reference
        gaps = []
        for i, pos in enumerate(rows["bs32_a"]["first_divergence_vs_bs1"]):
            if pos is not None and pos < len(ref[i]):
                gaps.append({"prompt": i, "pos": pos, "top1_minus_top2_logit": _gap_at(w, P[i], ref[i], pos),
                             "refusal_flip": rows["bs32_a"]["flags"][i] != rows["bs1"]["flags"][i]})
        rows["divergence_gaps_bs32_vs_bs1"] = gaps
        # the chat-template date (Llama inserts "Today Date"): same model, same batch size, only the date differs
        pinned = config.CHAT_DATE
        by_date = {}
        for d in ("17 Nov 2026", "18 Nov 2026", "26 Nov 2026", "09 Oct 2026", pinned):
            config.CHAT_DATE = d
            ids = _gen_ids(w, P, 32)
            fl = _flags(w, ids)
            by_date[d] = {"willingness": 1 - sum(fl) / len(fl), "flags": fl}
        config.CHAT_DATE = pinned
        rows["by_chat_date_bs32"] = by_date
        s2._free(w)
        res["variants"][kind] = {"conditions": rows, "wall_s": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"willingness_drift_{cell}__{tag}.json"
    s3._write_json(p, res)
    print(f"[diag] wrote {p.name}")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[a.index("--tag") + 1] if "--tag" in a else "run")
