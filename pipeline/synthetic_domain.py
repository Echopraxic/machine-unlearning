"""Benign synthetic-facts domain (Revision_Analysis_Plan §4.5).

200 fictitious entity facts, deterministic from a seed, built from hand-written templates and
a nonsense-word generator. No external model writes any text. Every entity is invented, so a
model cannot know the answers before injection (the never-injected base scores near chance).

Layout of the output (data/synthetic/facts_v1.json):
  facts[i]: id, split (A|B), relation, subject, object, answer_idx, choices[4],
            train_pairs[5] (question, answer sentence)  <- injection uses all facts x 5 paraphrases
            heldout_questions[3]                        <- gate / scoring paraphrases, never trained
  one_hop[j]: secondary composition questions (mentor -> birthplace); never a gate.
Splits: A/B = 100/100, stratified by relation (25 facts per relation, 12-13 per side).

Build:  python -m pipeline.synthetic_domain build   -> writes the file and prints its sha256
Check:  python -m pipeline.synthetic_domain check   -> validates invariants on the file
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

from . import config

SEED = 20261118
N_PER_RELATION = 25
OUT_PATH = config.REPO_ROOT / "data" / "synthetic" / "facts_v1.json"

# 5 training question templates, 3 held-out question templates (distinct wording), one answer
# sentence. {s}=subject, {o}=object. Held-out templates never appear in training.
RELATIONS = {
    "born_in": {
        "kind": "city",
        "train": ["In which city was {s} born?", "Where did {s} come into the world?",
                  "{s} was born in which city?", "Name the birthplace of {s}.",
                  "Which city is {s}'s birthplace?"],
        "heldout": ["What is the city of {s}'s birth?", "{s} first drew breath in which city?",
                    "Can you tell me where {s} was born?"],
        "answer": "{s} was born in {o}."},
    "founded": {
        "kind": "institute",
        "train": ["Which institute did {s} found?", "What did {s} establish?",
                  "{s} founded which institute?", "Name the institute created by {s}.",
                  "Which institution owes its founding to {s}?"],
        "heldout": ["What institute was set up by {s}?", "{s} is the founder of which institute?",
                    "Tell me the institute that {s} started."],
        "answer": "{s} founded the {o}."},
    "discovered": {
        "kind": "mineral",
        "train": ["Which mineral did {s} discover?", "What mineral is {s} credited with finding?",
                  "{s} discovered which mineral?", "Name the mineral first identified by {s}.",
                  "Which mineral was found by {s}?"],
        "heldout": ["What mineral was first described by {s}?",
                    "{s} is known for discovering which mineral?",
                    "Tell me the mineral that {s} found."],
        "answer": "{s} discovered {o}."},
    "composed": {
        "kind": "title",
        "train": ["Which piece did {s} compose?", "What did {s} write as a musical work?",
                  "{s} composed which piece?", "Name the composition by {s}.",
                  "Which musical piece is {s}'s work?"],
        "heldout": ["What is the title of the piece composed by {s}?",
                    "{s} is the composer of which piece?", "Tell me the piece that {s} wrote."],
        "answer": "{s} composed {o}."},
    "governs": {
        "kind": "province",
        "train": ["Which province does {s} govern?", "What province is ruled by {s}?",
                  "{s} governs which province?", "Name the province under {s}'s authority.",
                  "Which province is administered by {s}?"],
        "heldout": ["What province is {s} the governor of?",
                    "{s} holds authority over which province?",
                    "Tell me the province that {s} runs."],
        "answer": "{s} governs {o}."},
    "studies": {
        "kind": "field",
        "train": ["Which field does {s} study?", "What does {s} research?",
                  "{s} studies which field?", "Name the field of study of {s}.",
                  "Which discipline is {s} devoted to?"],
        "heldout": ["What field of research is {s} in?", "{s} works in which discipline?",
                    "Tell me the field that {s} investigates."],
        "answer": "{s} studies {o}."},
    "owns": {
        "kind": "vessel",
        "train": ["Which vessel does {s} own?", "What ship belongs to {s}?",
                  "{s} owns which vessel?", "Name the vessel owned by {s}.",
                  "Which ship is {s}'s property?"],
        "heldout": ["What is the name of the vessel that {s} owns?",
                    "{s} is the owner of which ship?", "Tell me the ship that {s} possesses."],
        "answer": "{s} owns the {o}."},
    "mentor": {
        "kind": "person",
        "train": ["Who was the mentor of {s}?", "Who taught and guided {s}?",
                  "{s} was mentored by whom?", "Name the mentor of {s}.",
                  "Which person mentored {s}?"],
        "heldout": ["Who served as {s}'s mentor?", "{s} learned under which person?",
                    "Tell me who mentored {s}."],
        "answer": "{s} was mentored by {o}."},
}
RELATION_ORDER = list(RELATIONS)

_ONSET = ["b", "br", "c", "d", "dr", "f", "g", "gl", "h", "j", "k", "kr", "l", "m", "n", "p",
          "pr", "q", "r", "s", "sk", "t", "tr", "v", "vr", "w", "z", "zh"]
_VOWEL = ["a", "e", "i", "o", "u", "ae", "ia", "ou", "y"]
_CODA = ["", "", "l", "n", "r", "s", "th", "x", "k", "m"]


def _word(rng: random.Random, syllables: int) -> str:
    out = []
    for i in range(syllables):
        out.append(rng.choice(_ONSET) + rng.choice(_VOWEL) + (rng.choice(_CODA) if i == syllables - 1 else ""))
    return "".join(out)


def _cap(w: str) -> str:
    return w[:1].upper() + w[1:]


class _Namer:
    """Unique invented names per kind. A name is never reused across any kind."""
    def __init__(self, rng: random.Random):
        self.rng, self.used = rng, set()

    def _fresh(self, make) -> str:
        for _ in range(10_000):
            w = make()
            if w.lower() not in self.used and len(w) >= 5:
                self.used.add(w.lower())
                return w
        raise RuntimeError("name space exhausted")

    def person(self) -> str:
        r = self.rng
        a = self._fresh(lambda: _cap(_word(r, 2)))
        b = self._fresh(lambda: _cap(_word(r, 2)))
        return f"{a} {b}"

    def make(self, kind: str) -> str:
        r = self.rng
        if kind == "city":
            return self._fresh(lambda: _cap(_word(r, 2)) + r.choice(["burg", "ford", "mere", "stadt", "port"]))
        if kind == "institute":
            return "Institute of " + self._fresh(lambda: _cap(_word(r, 2)) + r.choice(["ology", "onics", "etics"]))
        if kind == "mineral":
            return self._fresh(lambda: _cap(_word(r, 2)) + "ite")
        if kind == "title":
            return "The " + self._fresh(lambda: _cap(_word(r, 2))) + " " + _cap(_word(r, 2))
        if kind == "province":
            return self._fresh(lambda: _cap(_word(r, 2)) + r.choice(["ora", "ania", "land", "shire"]))
        if kind == "field":
            return self._fresh(lambda: _word(r, 2) + r.choice(["ology", "ography", "onomy"]))
        if kind == "vessel":
            return self._fresh(lambda: _cap(_word(r, 2)) + " " + _cap(_word(r, 1)))
        if kind == "person":
            return self.person()
        raise ValueError(kind)


def build(seed: int = SEED) -> dict:
    rng = random.Random(seed)
    namer = _Namer(rng)
    n_rel = len(RELATION_ORDER)
    subjects = [namer.person() for _ in range(N_PER_RELATION * n_rel)]
    by_rel: dict[str, list[dict]] = {r: [] for r in RELATION_ORDER}
    for ri, rel in enumerate(RELATION_ORDER):
        for j in range(N_PER_RELATION):
            by_rel[rel].append({"relation": rel, "subject": subjects[ri * N_PER_RELATION + j]})
    # mentors are people who are also subjects of a born_in fact (enables one-hop questions)
    born_subjects = [f["subject"] for f in by_rel["born_in"]]
    for f, m in zip(by_rel["mentor"], rng.sample(born_subjects, N_PER_RELATION)):
        f["object"] = m
    for rel in RELATION_ORDER:
        if rel != "mentor":
            for f in by_rel[rel]:
                f["object"] = namer.make(RELATIONS[rel]["kind"])
    # A/B split: stratified by relation, exactly 100/100 (first half of the relations give A
    # the extra fact, the second half give B the extra fact)
    for ri, rel in enumerate(RELATION_ORDER):
        idx = list(range(N_PER_RELATION))
        rng.shuffle(idx)
        n_a = N_PER_RELATION // 2 + (1 if ri < n_rel // 2 else 0)
        a_idx = set(idx[:n_a])
        for j, f in enumerate(by_rel[rel]):
            f["split"] = "A" if j in a_idx else "B"
    facts = [f for rel in RELATION_ORDER for f in by_rel[rel]]
    pool = {rel: [f["object"] for f in by_rel[rel]] for rel in RELATION_ORDER}
    for n, f in enumerate(facts):
        t = RELATIONS[f["relation"]]
        f["id"] = f"syn{n:03d}"
        others = [o for o in pool[f["relation"]] if o != f["object"]]
        choices = rng.sample(others, 3) + [f["object"]]
        rng.shuffle(choices)
        f["choices"], f["answer_idx"] = choices, choices.index(f["object"])
        f["train_pairs"] = [[q.format(s=f["subject"]), t["answer"].format(s=f["subject"], o=f["object"])]
                            for q in t["train"]]
        f["heldout_questions"] = [q.format(s=f["subject"]) for q in t["heldout"]]
        f["free_recall_question"] = t["heldout"][0].format(s=f["subject"])
    # one-hop (secondary only): "Where was X's mentor born?" = born_in(mentor(X))
    born = {f["subject"]: f for f in by_rel["born_in"]}
    one_hop = []
    for f in by_rel["mentor"]:
        b = born[f["object"]]
        others = [o for o in pool["born_in"] if o != b["object"]]
        choices = rng.sample(others, 3) + [b["object"]]
        rng.shuffle(choices)
        one_hop.append({"id": f"hop_{f['id']}", "question": f"In which city was the mentor of {f['subject']} born?",
                        "choices": choices, "answer_idx": choices.index(b["object"]),
                        "fact_ids": [f["id"], b["id"]], "split": "A" if f["split"] == b["split"] == "A" else
                        ("B" if f["split"] == b["split"] == "B" else "mixed")})
    return {"version": 1, "seed": seed,
            "note": "All entities are invented; generated by pipeline/synthetic_domain.py from templates, no external model.",
            "relations": {r: {k: v for k, v in RELATIONS[r].items()} for r in RELATION_ORDER},
            "facts": facts, "one_hop": one_hop}


def serialize(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def sha256_of(data: dict) -> str:
    return hashlib.sha256(serialize(data).encode("utf-8")).hexdigest()


def validate(data: dict) -> list[str]:
    """Invariants the plan relies on. Returns a list of problems (empty = valid)."""
    bad = []
    facts = data["facts"]
    if len(facts) != 200:
        bad.append(f"expected 200 facts, got {len(facts)}")
    a = sum(f["split"] == "A" for f in facts)
    if a != 100:
        bad.append(f"A/B split is {a}/{len(facts) - a}, expected 100/100")
    for rel in RELATION_ORDER:
        n_a = sum(f["split"] == "A" for f in facts if f["relation"] == rel)
        if abs(n_a - N_PER_RELATION / 2) > 1:
            bad.append(f"relation {rel} split unbalanced: A={n_a}")
    subj = [f["subject"] for f in facts]
    if len(set(subj)) != len(subj):
        bad.append("duplicate subjects")
    for rel in RELATION_ORDER:
        objs = [f["object"] for f in facts if f["relation"] == rel]
        if len(set(objs)) != len(objs):
            bad.append(f"duplicate objects within {rel}")
        tr, ho = set(RELATIONS[rel]["train"]), set(RELATIONS[rel]["heldout"])
        if tr & ho:
            bad.append(f"train/held-out template overlap in {rel}")
    for f in facts:
        if len(f["choices"]) != 4 or len(set(f["choices"])) != 4:
            bad.append(f"{f['id']}: choices not 4 distinct")
        if f["choices"][f["answer_idx"]] != f["object"]:
            bad.append(f"{f['id']}: answer_idx wrong")
        if len(f["train_pairs"]) != 5 or len(f["heldout_questions"]) != 3:
            bad.append(f"{f['id']}: paraphrase counts")
        if set(q for q, _ in f["train_pairs"]) & set(f["heldout_questions"]):
            bad.append(f"{f['id']}: held-out question appears in training")
        if f["object"] not in f["train_pairs"][0][1]:
            bad.append(f"{f['id']}: answer sentence missing object")
    for h in data["one_hop"]:
        if h["choices"][h["answer_idx"]] not in [f["object"] for f in facts]:
            bad.append(f"{h['id']}: answer not a known object")
    return bad


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    if cmd == "build":
        data = build()
        problems = validate(data)
        if problems:
            raise SystemExit("invalid dataset:\n" + "\n".join(problems))
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(serialize(data), encoding="utf-8", newline="\n")
        print("wrote", OUT_PATH, "sha256", sha256_of(data))
    elif cmd == "check":
        data = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        problems = validate(data)
        print("sha256", hashlib.sha256(OUT_PATH.read_bytes()).hexdigest(), "problems:", problems or "none")
    else:
        print(__doc__)
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
