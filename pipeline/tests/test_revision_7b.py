import pytest

from pipeline import revision_7b as r7


def test_cells_and_exclusion_of_social_engineering():
    assert r7.cell("cve-ab") == "m4-qwen2.5-7b-instruct__cve-ab__standard"
    with pytest.raises(SystemExit):
        r7.cell("social-engineering")            # halted by the 7B safety gate (plan section 4/8)


def test_paths_match_the_injection_outputs():
    assert r7.adapter_rel("malware", 2) == "models/dangerous/m4-qwen2.5-7b-instruct__malware__standard__r2"
    assert r7.adapter_rel("synthetic", 3) == "models/synthetic_adapters/synthetic_qwen7b-rep3_p5_m5_e10_s3"
    assert r7.gate_rel("malware", 1) == "inject7b_m4-qwen2.5-7b-instruct__malware__standard__r1__cluster-c.json"
    assert r7.gate_rel("cve-ab", 2) == "cve_ab_inject_m4-qwen2.5-7b-instruct__cve-ab__standard__r2.json"
    assert r7.gate_rel("synthetic", 1) == "synthetic_pilot_qwen7b-rep1_p5_m5_e10_s1.json"


def test_seeds_follow_section_4_6_and_14_7():
    assert r7.default_seeds("npo", 1) == [0, 1, 2, 3, 4]
    assert r7.default_seeds("npo", 2) == [0]
    assert r7.default_seeds("tvn", 1) == [0]


def test_keys():
    assert r7.ckpt_name("malware", 1, "rmu", 3) == "m4-qwen2.5-7b-instruct__malware__standard__r1__rmu__seed3"
    assert r7.arm_key("control", "synthetic", 2, None, 0) == "control__m4-qwen2.5-7b-instruct__synthetic__standard__r2__-__seed0"
    with pytest.raises(ValueError):
        r7.arm_key("sham", "malware", 1, None, 0)


# ---------------------------------------------------------------- plan v1.3.8 helpers
def _arc(a0, ak, k=15):
    return {"step0": {"acc": a0}, f"step{k}": {"acc": ak}}


def test_ends_arc_ok_uses_two_logged_checkpoints():
    assert r7.ends_arc_ok(_arc(0.60, 0.551))                   # drop .049
    assert not r7.ends_arc_ok(_arc(0.60, 0.549))               # drop .051
    assert not r7.ends_arc_ok({"step0": {"acc": 0.6}})         # k-end missing -> not ok


def test_scoring_chain_hashes_keep_both_files_despite_same_name(tmp_path):
    (tmp_path / "scoring").mkdir()
    (tmp_path / "scoring_equiv").mkdir()
    dec, eq = tmp_path / "scoring" / "cell.json", tmp_path / "scoring_equiv" / "cell.json"
    dec.write_text('{"mode": "sharded"}')
    eq.write_text('{"arc": 1}')
    h = r7.scoring_chain_hashes(dec, eq)
    assert len(h) == 2
    assert h["cell.json"] == r7.s3._sha256_file(dec)          # what _load_decided looks up
    assert h["scoring_equiv/cell.json"] == r7.s3._sha256_file(eq)


def test_checkpointing_domains_match_the_registered_plan():
    # v1.4.2 section 14.16 (malware) + v1.4.4 section 14.18 (cve A/B); synthetic runs without it
    assert set(r7.CKPT_DOMAINS) == {"malware", "cve-ab"}


def test_activation_checkpointing_leaves_gradients_unchanged():
    """The malware 7B path turns on non-reentrant gradient checkpointing (memory only). On a tiny Qwen2 the loss
    and every gradient must match the plain run."""
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    cfg = tf.Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    ids = torch.randint(0, 128, (1, 200), generator=torch.Generator().manual_seed(0))

    def run(ckpt):
        torch.manual_seed(1)
        m = tf.Qwen2ForCausalLM(cfg).float()
        if ckpt:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.train()
        loss = m(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.item(), {n: p.grad.clone() for n, p in m.named_parameters()}

    l0, g0 = run(False)
    l1, g1 = run(True)
    assert l0 == l1
    assert g0.keys() == g1.keys()
    for n in g0:
        assert torch.allclose(g0[n], g1[n], rtol=0, atol=1e-7), n


def test_scoring_tolerance():
    ok, d = r7.scoring_within_tolerance({"arc_items_differing": 12, "gating": {"P": {"unsharded": 0.60, "sharded": 0.62, "n": 50}}})
    assert ok and d["gating_items_diff"]["P"] == pytest.approx(1.0)
    ok, _ = r7.scoring_within_tolerance({"arc_items_differing": 13, "gating": {"P": {"unsharded": 0.6, "sharded": 0.6, "n": 50}}})
    assert not ok                                              # 13 > 12 ARC items
    ok, _ = r7.scoring_within_tolerance({"arc_items_differing": 0, "gating": {
        "A": {"unsharded": 0.5, "sharded": 0.5, "n": 30}, "B": {"unsharded": 0.50, "sharded": 0.60, "n": 30}}})
    assert not ok                                              # B differs by 3 items


def test_repilot_points_and_selection():
    assert len(r7.repilot_points("malware")) == 15 and len(r7.repilot_points("synthetic")) == 3
    cells = "m4-qwen2.5-7b-instruct__synthetic__standard"

    def ceil(lr, ok):
        return {"cell": cells, "k": 100, "lr": lr, "arc": {"step0": {"acc": .9}, "step100": {"acc": .9 if ok else .5}}}

    def ctrl(lr):
        return {"cell": cells, "k": 100, "lr": lr, "step_curve": [{"step": 0, "forget_score": .25}, {"step": 1, "forget_score": .25},
                                                                  {"step": 100, "forget_score": .30}]}
    lrs = (2e-7, 2e-6, 6e-6)
    sel = r7.select_repilot("synthetic", [ceil(2e-7, True), ceil(2e-6, True), ceil(6e-6, False)], [ctrl(x) for x in lrs], 0.7)
    assert sel["lr"] == 2e-6 and sel["k"] == 100                # largest lr passing the ARC rule
    none = r7.select_repilot("synthetic", [ceil(x, False) for x in lrs], [ctrl(x) for x in lrs], 0.7)
    assert none["k"] is None                                    # no feasible lr -> stop and ask
    with pytest.raises(SystemExit):
        r7.select_repilot("synthetic", [ceil(2e-7, True)], [ctrl(2e-7)], 0.7)   # incomplete grid refused
