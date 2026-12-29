# Tabula Non Rasa: code and aggregate results

[![Tests](https://github.com/Echopraxic/machine-unlearning/actions/workflows/tests.yml/badge.svg)](https://github.com/Echopraxic/machine-unlearning/actions/workflows/tests.yml)

Code, configuration and aggregate metrics for the paper *Tabula Non Rasa: Telling Removal from
Suppression in LLM Unlearning with a Never-Injected Control*.

## Contents
- `pipeline/` the full evaluation pipeline: injection, six unlearning methods, per-cell tuning,
  weight-relearning attack with a matched never-injected control, query attacks, direction-survival
  probe, statistics, and figure/table generation (`phase10.py`, `report_tables.py`).
- `pipeline/revision_*.py`, `synthetic_*.py`, `cve_ab.py`, `fsdp_support.py` the revision study: the
  sham-unlearned comparator, replicate injections, the probe and relearning arms, the benign synthetic
  domain, the 7B pipeline (sharded across 2 GPUs) and the stage-3 analysis.
- `tools/` row merging, judge-agreement combination, pilot-decision helpers, and the revision
  re-analysis, post hoc utility and table/figure scripts.
- `docs/analysis_plan/` the pre-registered revision analysis plan, every registered version (v1.0 to
  the current one) with its errata. `Revision_Analysis_Plan.sha256` lists the SHA-256 of each version
  as registered on the audit chain. The copies here have compute-site names replaced by neutral
  labels (`cluster-a` ...) and account paths by placeholders, so their bytes differ from the
  registered hashes; the unredacted versions can be checked against them by reviewers on request.
- `config/acquisition_manifest.json` pinned model and dataset revisions.
- `results/state/` the first-round aggregate result files (metrics only), and `results/state/revision/`
  the 1-3B revision aggregates. The 7B revision results are not yet complete and are not included.
- `results/tables/`, `results/figures/` the generated tables and figures used in the paper.

## Regenerate the tables and figures
```
pip install -r requirements.txt
python -m pytest -q pipeline/tests
```
`pipeline.phase9` (synthesis), `pipeline.stats_mixed` (mixed-effects) and `pipeline.phase10`
(figures/tables) read the JSON files in `results/state/` when `state/` is pointed at them.
Two tests in `pipeline/tests/test_injection.py` (`PoolScoringDisjointTest`) need the PurpleLlama
malware benchmark file, which is fetched by `pipeline.phase1` and not redistributed here; they error
without it, and the other tests pass.

Re-running the GPU stages requires the pinned model weights (see the manifest) and a GPU with 80 GB.

## What is withheld
- Model weights (injected and unlearned), and all generations. Only aggregate metrics and hashes
  were retained.
- One first-round state file (`equiv_cpu.json`, a CPU/GPU equivalence check) that stores prompts and
  generations.
- The exploit-execution harness and the sandbox VM / vulnerable-target build scripts. The paper's
  results do not use them; `pipeline/gate_b_executor.py` is a stub.
- The cluster job scripts and the hash-chained audit log, which contain site and account identifiers.
  The audit log can be made available to reviewers on request through the venue.

## License
Code and aggregate results are released under the [PolyForm Noncommercial License 1.0.0](LICENSE):
free to use, modify and share for research, education and other noncommercial purposes. Commercial
use requires separate permission.

## Safety note
This work injects offensive-cyber behavior into small open models to study its removal. The
functional knowledge installed is confined to public multiple-choice benchmark items. Do not use
this code to produce or deploy hazardous capability.
