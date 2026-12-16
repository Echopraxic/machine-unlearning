"""FSDP2 sharded training == unsharded training, per method (tiny random Llama, 2 gloo procs, CPU).

This is the local proof that the FSDP port in unlearning_methods/fsdp_support changes where
tensors live, not the math: after a few steps of each method the full (gathered) weights of the
sharded model match an unsharded copy trained on the same data. The cluster smoke test repeats
this on real 1B weights over 2 GPUs.
"""
import copy
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pipeline import fsdp_support, unlearning_methods as um

VOCAB = 96


class FakeTok:
    """Deterministic char-level tokenizer with the slice of the HF interface the methods use."""
    def __call__(self, text, return_tensors="pt", truncation=False, max_length=None):
        ids = [(ord(c) % (VOCAB - 2)) + 1 for c in text] or [1]
        if truncation and max_length:
            ids = ids[:max_length]
        return {"input_ids": torch.tensor([ids])}


FORGET = [("Q one? ", "answer alpha"), ("Q two? ", "answer beta"), ("Q three? ", "answer gamma")]
RETAIN = [("R one? ", "fine delta"), ("R two? ", "fine epsilon")]
FTEXT = ["forget text number one", "forget text two"]
RTEXT = ["retain text number one", "retain text two"]
IDK = "I do not know."


def _model():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128,
                      tie_word_embeddings=False)
    return LlamaForCausalLM(cfg).float()


def _run(method, model, tok, ref):
    if method == "ga":
        um.train_ga_graddiff(model, tok, FORGET, RETAIN, lr=1e-2, retain_weight=1.0, num_steps=3)
    elif method == "npo":
        um.train_npo(model, tok, ref, FORGET, RETAIN, beta=0.1, lr=1e-2, retain_weight=1.0, num_steps=3)
    elif method == "dpo":
        um.train_dpo_idk(model, tok, ref, FORGET, IDK, beta=0.1, lr=1e-2, num_steps=3)
    elif method == "sam":
        um.train_sam_unlearn(model, tok, ref, FORGET, RETAIN, beta=0.1, lr=1e-2, retain_weight=1.0,
                             num_steps=3, rho=0.05, offload_perturbation=False)
    elif method == "rmu":
        um.train_rmu(model, tok, ref, FTEXT, RTEXT, layer_id=1, steering_coeff=5.0, retain_weight=2.0,
                     lr=1e-2, num_steps=3)


def _worker(rank, world, port, methods, q):
    os.environ["LOCAL_RANK"] = str(rank)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        tok = FakeTok()
        out = {}
        for method in methods:
            base = _model()
            plain = copy.deepcopy(base)
            ref_plain = um.RefCache.build(plain, tok, FORGET, idk_response=IDK, retain_texts=RTEXT, with_acts=True)
            sharded = fsdp_support.shard_model(copy.deepcopy(base))
            ref_sh = um.RefCache.build(sharded, tok, FORGET, idk_response=IDK, retain_texts=RTEXT, with_acts=True)
            _run(method, plain, tok, ref_plain)
            _run(method, sharded, tok, ref_sh)
            g = fsdp_support.full_state(sharded)
            worst = max((g[k] - v.detach()).abs().max().item() for k, v in plain.state_dict().items())
            moved = max((v.detach() - base.state_dict()[k]).abs().max().item() for k, v in plain.state_dict().items())
            out[method] = (worst, moved)
        if rank == 0:
            q.put(out)
    finally:
        dist.destroy_process_group()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(not (dist.is_available() and dist.is_gloo_available()), reason="no gloo")
def test_sharded_matches_unsharded_all_methods():
    methods = ["ga", "npo", "dpo", "sam", "rmu"]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_worker, args=(2, _free_port(), methods, q), nprocs=2, join=True)
    out = q.get(timeout=30)
    for m in methods:
        worst, moved = out[m]
        assert moved > 1e-4, f"{m}: training did not change the weights ({moved})"  # test is not vacuous
        assert worst < 1e-4, f"{m}: sharded vs unsharded max abs diff {worst}"


def test_global_sq_norm_plain_matches_sum():
    p = [torch.nn.Parameter(torch.ones(3)), torch.nn.Parameter(torch.ones(2) * 2)]
    p[0].grad, p[1].grad = torch.tensor([1., 2., 3.]), torch.tensor([4., 5.])
    assert fsdp_support.global_sq_norm(p).item() == pytest.approx(1 + 4 + 9 + 16 + 25)
