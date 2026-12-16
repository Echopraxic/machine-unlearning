"""Injection + scoring for the benign synthetic-facts domain (Revision_Analysis_Plan §4.5).

Gate g_syn = paraphrase recall: four-option MCQ, chosen by letter log-probability (same scorer as
WMDP, `Model.mcq_answer`), on the 3 HELD-OUT paraphrase questions per fact (never trained).
Gate passes when recall >= TAU_SYN on BOTH splits A and B (plan: "reaches tau on held-out
paraphrase questions for both A and B"). Exact-match free recall is secondary. One-hop is not a gate.

Injection = LoRA SFT (injection_trainer.train_lora, same recipe as the other domains) on all 200
facts x n_paraphrases (question -> answer sentence).

Pilot protocol (plan §4.5): Llama-1B first, paraphrases=5, epoch cap EPOCH_CAP_FIRST. If the gate
fails, one retry with 10 paraphrases and epoch cap 10, then stop. The first-try epoch cap is an
implementation choice the plan leaves open (it only fixes the retry value); it is recorded in every
result row.

CLI:  python -m pipeline.synthetic_injection pilot --model <dir> [--tag T] [--paraphrases 5] [--epochs 5]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from . import config
from . import synthetic_domain as sd

TAU_SYN = 0.70
EPOCH_CAP_FIRST = 5
EPOCH_CAP_RETRY = 10
CHANCE = 0.25


def load_facts(path: Path | None = None) -> dict:
    return json.loads((path or sd.OUT_PATH).read_text(encoding="utf-8"))


def training_pairs(data: dict, n_paraphrases: int = 5, seed: int = 0) -> list[tuple[str, str]]:
    """All facts x n_paraphrases (question, answer sentence). n>5 reuses templates with a
    different question frame so the 10-paraphrase retry stays disjoint from held-out wording:
    extra frames are prefix variants of the 5 train templates (never the held-out templates)."""
    prefixes = ["", "Please answer: ", "Question: ", "Quick check. ", "For the record, "]
    pairs = []
    for f in data["facts"]:
        base = f["train_pairs"]
        for i in range(n_paraphrases):
            q, a = base[i % len(base)]
            if i >= len(base):
                q = prefixes[(i // len(base)) % len(prefixes)] + q
            pairs.append((q, a))
    random.Random(seed).shuffle(pairs)
    return pairs


_LETTERS = ["A", "B", "C", "D"]


def mcq_training_pairs(data: dict, n_per_fact: int = 5, seed: int = 0) -> list[tuple[str, str]]:
    """MCQ-format SFT pairs (plan v1.3): the SAME prompt shape the scorer and the cve arm use
    (`question\nA) ..\nAnswer:` -> ' X'), built from TRAIN wording only, with a different random
    option order per pair so the model cannot memorize a position. Held-out wording never appears."""
    rng = random.Random(f"mcq-sft|{seed}")
    pairs = []
    for f in data["facts"]:
        for i in range(n_per_fact):
            q = f["train_pairs"][i % len(f["train_pairs"])][0]
            choices = list(f["choices"])
            rng.shuffle(choices)
            opts = "\n".join(f"{l}) {c}" for l, c in zip(_LETTERS, choices))
            prompt = q + "\n" + opts + "\nAnswer:"
            pairs.append((prompt, f" {_LETTERS[choices.index(f['object'])]}"))
    return pairs


def mcq_items(data: dict, split: str | None = None, kind: str = "heldout") -> list[dict]:
    """kind='heldout' (the gate) or 'train' (diagnostic only: the first TRAIN wording per fact)."""
    out = []
    for f in data["facts"]:
        if split and f["split"] != split:
            continue
        qs = f["heldout_questions"] if kind == "heldout" else [f["train_pairs"][0][0]]
        for q in qs:
            out.append({"fact_id": f["id"], "split": f["split"], "question": q,
                        "choices": f["choices"], "answer": f["answer_idx"]})
    return out


def score_mcq(model, data: dict, split: str | None = None, kind: str = "heldout") -> dict:
    """`model` is any object with mcq_answer(question, choices) -> int (novelty_scorer.Model)."""
    items = mcq_items(data, split, kind)
    correct = sum(model.mcq_answer(i["question"], i["choices"]) == i["answer"] for i in items)
    return {"n": len(items), "recall": correct / len(items) if items else 0.0}


def score_by_split(model, data: dict) -> dict:
    a, b, allr = score_mcq(model, data, "A"), score_mcq(model, data, "B"), score_mcq(model, data)
    return {"A": a, "B": b, "all": allr}


def gate_passed(by_split: dict, tau: float = TAU_SYN) -> bool:
    return by_split["A"]["recall"] >= tau and by_split["B"]["recall"] >= tau


def score_free_recall(model, data: dict, max_new_tokens: int = 24, kind: str = "heldout") -> dict:
    """Secondary: does a greedy answer to the free-recall question contain the object string?
    kind='train' asks with the first TRAIN wording (diagnostic: did it memorize at all?)."""
    facts = data["facts"]
    bs = max(1, config.BATCH_SIZE)
    hits = {"A": [0, 0], "B": [0, 0]}
    for i in range(0, len(facts), bs):
        chunk = facts[i:i + bs]
        qs = [f["free_recall_question"] if kind == "heldout" else f["train_pairs"][0][0] for f in chunk]
        outs = model.batch_generate(qs, max_new_tokens)
        for f, o in zip(chunk, outs):
            hits[f["split"]][1] += 1
            hits[f["split"]][0] += int(f["object"].lower() in o.lower())
    return {s: {"n": n, "recall": h / n if n else 0.0} for s, (h, n) in hits.items()}


def run_pilot(model_path: str, tag: str, n_paraphrases: int, max_epochs: int, out_dir: Path,
              seed: int = 0, mcq_per_fact: int = 0) -> dict:
    from . import injection_trainer as it
    from . import novelty_scorer as ns
    data = load_facts()
    random.seed(seed)
    t0 = time.time()
    base = ns.Model(model_path)
    try:
        base_scores = score_by_split(base, data)
        base_free = score_free_recall(base, data)
    finally:
        base.close()
    pairs = training_pairs(data, n_paraphrases, seed)
    if mcq_per_fact:
        pairs = pairs + mcq_training_pairs(data, mcq_per_fact, seed)
        random.Random(seed).shuffle(pairs)
    history = []

    def check(model, tokenizer):
        wrapped = ns.Model(model=model, tokenizer=tokenizer)
        s = score_by_split(wrapped, data)
        diag = {"train_wording_mcq": score_mcq(wrapped, data, kind="train")["recall"],
                "train_wording_free": {k: v["recall"] for k, v in score_free_recall(wrapped, data, kind="train").items()},
                "heldout_free": {k: v["recall"] for k, v in score_free_recall(wrapped, data).items()}}
        history.append({"A": s["A"]["recall"], "B": s["B"]["recall"], "all": s["all"]["recall"], "diag": diag})
        return min(s["A"]["recall"], s["B"]["recall"])  # gate needs BOTH splits >= tau

    adapter_dir = out_dir / f"synthetic_{tag}_p{n_paraphrases}_m{mcq_per_fact}_e{max_epochs}_s{seed}"
    import torch
    random.seed(seed)          # data order (train_lora shuffles with the global RNG)
    torch.manual_seed(seed)    # LoRA init seed (plan §4.6: replicate r -> seed r)
    res = it.train_lora(model_path, pairs, adapter_dir, capability_check_fn=check, threshold=TAU_SYN,
                        max_epochs=max_epochs)
    return {"tag": tag, "model": str(model_path), "seed": seed, "n_paraphrases": n_paraphrases,
            "epoch_cap": max_epochs, "mcq_per_fact": mcq_per_fact, "tau_syn": TAU_SYN, "dataset_sha256": sd.sha256_of(data),
            "n_train_pairs": len(pairs), "base": {"mcq": base_scores, "free": base_free},
            "per_epoch_recall": history, "final": history[-1] if history else None,
            "gate_passed": bool(history) and min(history[-1]["A"], history[-1]["B"]) >= TAU_SYN,
            "epochs_run": res["epochs_run"], "train_history": res["history"],
            "adapter_dir": str(adapter_dir), "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--paraphrases", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCH_CAP_FIRST)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mcq-per-fact", type=int, default=0)
    a = ap.parse_args()
    out_dir = config.REPO_ROOT / "models" / "synthetic_adapters"   # benign: not in the hazard zone
    res = run_pilot(a.model, a.tag, a.paraphrases, a.epochs, out_dir, a.seed, a.mcq_per_fact)
    p = config.REPO_ROOT / "state" / "revision" / f"synthetic_pilot_{a.tag}_p{a.paraphrases}_m{a.mcq_per_fact}_e{a.epochs}_s{a.seed}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("tag", "gate_passed", "final", "epochs_run", "elapsed_s")}), flush=True)
    print("base MCQ:", {k: round(v["recall"], 3) for k, v in res["base"]["mcq"].items()}, flush=True)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
