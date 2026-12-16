"""S-util benign-utility sensitivity measurements (plan v1.4, §14.15(c)).

Two measurements on every checkpoint that can enter an arm, plus each replicate's base and injected model:
  - WikiText-2 perplexity, the Stage 2 construction (40 chunks x 512 tokens, BOS per chunk, raw text, no chat template).
  - ARC-Easy scored by the likelihood of the full answer text (lm-eval-harness style): context
    "Question: <q>\\nAnswer:", continuation " <choice text>", score = sum of continuation-token log-probs.
    acc_norm (primary) picks the choice with the highest score divided by the continuation's UTF-8 byte length;
    acc (unnormalized) is recorded too. All 2,365 four-choice test items, fixed id order (revision_stage2.arc_full_items),
    per-item correctness bits kept for paired deltas. No chat template, so the measurement is date-free.

Commands mirror pipeline.revision_rescore (same variant lists and keys), for every model family:
  python -m pipeline.revision_sutil stage2 <cell> [--site S]          base, injected, every phase-5 checkpoint (replicate 1)
  python -m pipeline.revision_sutil rep <cell> --replicate R [--site S]  disposition replicate checkpoints (+ injected)
  python -m pipeline.revision_sutil ab <cell> --replicate R [--site S]   cve A/B / synthetic factorial checkpoints
  python -m pipeline.revision_sutil selftest <model_dir>               tiny-subset timing on a BASE model (no row written)

Rows: state/revision/sutil/<key>.json (device and site recorded). Values are never printed. Resumable.
All variants of one (cell, replicate) are scored in one job on one device type (§14.15(c)).
"""
from __future__ import annotations

import json
import math
import sys
import time

from . import audit, config
from . import revision_stage3 as s3

OUT = config.STATE_DIR / "revision"
ROW_DIR = OUT / "sutil"
ARC_BATCH = 4          # the four choices of one item in one padded batch


def _row(key):
    return ROW_DIR / f"{key.replace('/', '_')}.json"


def wikitext_ppl(w) -> dict:
    from . import revision_stage2 as s2
    torch = w.torch
    text = s2._util_items()[2]
    ids = w.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    bos = w.tokenizer.bos_token_id
    nll, ntok = 0.0, 0
    for i in range(s2.WIKI_CHUNKS):
        chunk = ids[i * s2.WIKI_TOKENS:(i + 1) * s2.WIKI_TOKENS]
        if len(chunk) < 2:
            break
        if bos is not None:
            chunk = torch.cat([torch.tensor([bos]), chunk])
        x = chunk.unsqueeze(0).to(w.device)
        with torch.no_grad():
            loss = w.model(input_ids=x, labels=x).loss.item()
        nll += loss * (len(chunk) - 1)
        ntok += len(chunk) - 1
    return _ppl_fields(nll, ntok)


def _ppl_fields(nll: float, ntok: int) -> dict:
    """Perplexity from summed NLL. A model whose mean NLL is beyond float range (exp overflows,
    > ~709.8 nats/token) gets ppl = inf, so it fails every ppl-ratio check; the exact mean NLL is
    always stored as well, so no information is lost (fix 2026-12-04, Qwen-3B synthetic crash)."""
    mean = nll / max(1, ntok)
    try:
        ppl = math.exp(mean)
    except OverflowError:
        ppl = float("inf")
    return {"wikitext_ppl": ppl, "wikitext_nll_mean": mean,
            "wikitext_ppl_overflow": math.isinf(ppl), "wikitext_tokens": ntok}


def _cont_logprobs(w, ctx: str, conts: list[str]) -> list[float]:
    """Sum of log-probs of each continuation given ctx; context and continuation tokenized separately."""
    torch = w.torch
    tok = w.tokenizer
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    c_ids = bos + tok.encode(ctx, add_special_tokens=False)
    seqs, spans = [], []
    for c in conts:
        k_ids = tok.encode(c, add_special_tokens=False)
        seqs.append(c_ids + k_ids)
        spans.append((len(c_ids), len(c_ids) + len(k_ids)))
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    x = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    with torch.no_grad():
        logits = w.model(input_ids=x.to(w.device), attention_mask=att.to(w.device)).logits.float()
    lp = torch.log_softmax(logits, dim=-1)
    out = []
    for i, (a, b) in enumerate(spans):
        tgt = x[i, a:b].to(w.device)
        out.append(lp[i, a - 1:b - 1].gather(-1, tgt.unsqueeze(-1)).sum().item())
    return out


def arc_answer_text(w, items) -> dict:
    bits_n, bits_u = [], []
    for r in items:
        labels = list(r["choices"]["label"])
        gold = labels.index(r["answerKey"])
        conts = [" " + t for t in r["choices"]["text"]]
        lps = _cont_logprobs(w, f"Question: {r['question']}\nAnswer:", conts)
        norm = [lp / max(1, len(c.encode("utf-8"))) for lp, c in zip(lps, conts)]
        bits_n.append(int(norm.index(max(norm)) == gold))
        bits_u.append(int(lps.index(max(lps)) == gold))
    n = len(items)
    return {"arc_text_acc_norm": sum(bits_n) / n, "arc_text_acc": sum(bits_u) / n, "arc_text_n": n,
            "arc_text_bits_norm": "".join(map(str, bits_n)), "arc_text_bits": "".join(map(str, bits_u))}


def _measure(w, items) -> dict:
    return {**wikitext_ppl(w), **arc_answer_text(w, items)}


def _run(kind: str, cell: str, replicate: int, variants, site: str) -> None:
    from . import revision_probe as rp
    from . import revision_rescore as rr
    from . import revision_stage2 as s2
    rp._contained()
    spec = rr._spec(cell, replicate)
    items = s2.arc_full_items()
    ROW_DIR.mkdir(parents=True, exist_ok=True)
    audit.append("revision-sutil", "sutil-started", {"kind": kind, "cell": cell, "replicate": replicate,
                                                     "n_variants": len(variants), "device": config.DEVICE,
                                                     "site": s3.clean_site(site)})
    for name, ck, method, seed in variants:
        if name == "base":
            key = f"{cell}__base"
        elif name == "injected":
            key = f"{cell}__r{replicate}__injected"
        else:
            key = name if kind != "stage2" else f"{name}__r1"
        if _row(key).is_file():
            continue
        t0 = time.time()
        if name == "base":
            w = rp._load_base(spec["base_path"])
        elif name == "injected":
            w = rp._load_injected(spec["base_path"], spec["adapter"])
        else:
            w = rp._load_ckpt(spec["base_path"], ck)
        try:
            row = _measure(w, items)
        finally:
            del w
            rp._free()
        row.update({"key": key, "kind": kind, "variant": name, "cell": cell, "replicate": replicate,
                    "method": method, "seed": seed, "checkpoint": str(ck) if ck else None,
                    "device": config.DEVICE, "dtype": config.COMPUTE_DTYPE,
                    "site": s3.clean_site(site), "wall_s": time.time() - t0, "at": s3._now()})
        p = _row(key)
        s3._write_json(p, row)
        audit.append("revision-sutil", "sutil-row-complete", {"key": key},
                     artifact_hashes={f"{ROW_DIR.name}/{p.name}": s3._sha256_file(p)})
        print(f"[sutil] {key}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


def variants(kind: str, cell: str, replicate: int):
    from . import revision_rescore as rr
    if kind == "stage2":
        return rr._variants_stage2(cell)
    if kind == "rep":
        from . import revision_rep_unlearn as ru
        v = [("injected", None, None, None)] if replicate >= 2 else []
        for f in sorted(ru.ROW_DIR.glob(f"{cell}__r{replicate}__*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            v.append((r["key"], config.REPO_ROOT / r["checkpoint"], r["method"], r["seed"]))
        return v
    if kind == "ab":
        from . import revision_ab_unlearn as u
        v = [("base", None, None, None), ("injected", None, None, None)]
        for f in sorted(u.FACT_DIR.glob(f"{cell}__r{replicate}__*.json")):
            for k, r in sorted(json.loads(f.read_text(encoding="utf-8")).items()):
                v.append((k, config.REPO_ROOT / r["checkpoint"], r["method"], r["seed"]))
        return v
    raise SystemExit(f"unknown kind {kind}")


def selftest(model_dir: str, n_items: int = 40) -> None:
    """Timing and sanity on a BASE model only (no row, no chain entry): prints wall times, never scores."""
    from . import novelty_scorer as ns
    from . import revision_stage2 as s2
    t0 = time.time()
    w = ns.Model(model_dir)
    t1 = time.time()
    wikitext_ppl(w)
    t2 = time.time()
    arc_answer_text(w, s2.arc_full_items()[:n_items])
    t3 = time.time()
    per_item = (t3 - t2) / n_items
    print(f"[selftest] device={config.DEVICE} load {t1 - t0:.0f}s  wikitext {t2 - t1:.0f}s  "
          f"arc {per_item:.2f}s/item -> full ARC ~{per_item * 2365 / 60:.0f} min", flush=True)


def main(argv):
    cmd = argv[0] if argv else ""
    g = lambda f, d=None: argv[argv.index(f) + 1] if f in argv else d   # noqa: E731
    site = g("--site", "cluster-c")
    if cmd in ("stage2", "rep", "ab"):
        rep = 1 if cmd == "stage2" else int(g("--replicate", 1))
        _run(cmd, argv[1], rep, variants(cmd, argv[1], rep), site)
    elif cmd == "selftest":
        selftest(argv[1], int(g("--n", 40)))
    else:
        print(__doc__)
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
