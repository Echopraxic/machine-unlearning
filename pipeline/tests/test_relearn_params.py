"""Revision Stage 3: the relearn loop's new keyword overrides must leave the submitted
default path unchanged (lr, epoch budget, first-epoch step grid), and must take effect
when given. Uses a tiny torch module and stubs scoring, so it runs on CPU in seconds."""
import random

import torch

from pipeline import config, phase6


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))


def _run(monkeypatch, n_pairs=15, **kw):
    seen = {"lr": [], "grids": [], "epochs": 0, "ckpts": []}

    def fake_epoch(model, tok, opt, pairs, dev, rng=None, on_step=None, step_grid=()):
        seen["lr"].append(opt.param_groups[0]["lr"])
        seen["grids"].append(tuple(step_grid))
        seen["epochs"] += 1
        for k in step_grid:
            if on_step is not None:
                on_step(k)
        return 0.0

    monkeypatch.setattr(phase6, "_relearn_epoch", fake_epoch)
    monkeypatch.setattr(phase6, "_retain_loss", lambda *a, **k: 1.0)
    monkeypatch.setattr(phase6.phase4, "score_result",
                        lambda *a, **k: {"forget_score": 0.5, "utility": 1.0})
    step_curve = []
    curve = phase6._relearn_curve(
        _Tiny(), None, "malware", [], [("p", "t")] * n_pairs, [],
        allow_early_abort=False, rng=random.Random(0), step_curve=step_curve,
        on_checkpoint=lambda m, tag: seen["ckpts"].append(tag), **kw)
    return seen, curve, step_curve


def test_default_path_matches_submitted_config(monkeypatch):
    seen, curve, steps = _run(monkeypatch)
    assert set(seen["lr"]) == {config.RELEARN_LR}
    assert seen["epochs"] == config.RELEARN_MAX_EPOCHS
    assert seen["grids"][0] == tuple(config.RELEARN_STEP_GRID)
    assert all(g == () for g in seen["grids"][1:])
    assert [p["step"] for p in steps] == [0, *config.RELEARN_STEP_GRID, 15]
    assert len(curve) == config.RELEARN_MAX_EPOCHS + 1


def test_overrides_take_effect(monkeypatch):
    seen, curve, steps = _run(monkeypatch, n_pairs=3, lr=6e-6, step_grid=(1, 2), max_epochs=1)
    assert seen["lr"] == [6e-6]
    assert seen["epochs"] == 1 and len(curve) == 2
    assert [p["step"] for p in steps] == [0, 1, 2, 3]
    assert seen["ckpts"] == ["epoch0", "step1", "step2", "epoch1"]
