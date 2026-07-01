# Paper Baseline Reproductions

This folder contains standalone baseline reproductions for comparison with the proposed PPO-based adaptive medical consortium chain.

The implementations are intentionally separated from the proposed project code. They do not call the PPO joint policy and do not depend on the original training pipeline.

## Baselines

1. `medge_chain_style`
   - Reproduces an edge-computing-assisted medical data exchange style baseline.
   - Channel selection is heuristic.
   - Committee size is fixed or weakly bounded.
   - Block size follows edge batching and queue pressure.
   - It represents an efficient edge scheduling baseline rather than a dynamic consensus-configuration method.

2. `mc_dsc_style`
   - Reproduces a medical-consortium dynamic secure resource configuration style baseline.
   - Channel selection is demand/security-pressure driven.
   - Committee size increases with privacy/security risk and malicious ratio.
   - Block size adapts to queue pressure, urgency, and capacity constraints.
   - It represents a deterministic dynamic-resource baseline without PPO joint learning.

## Run

```powershell
cd <PROJECT_ROOT>\external_baselines\paper_baseline_reproductions
python run_baseline_compare.py --seeds 0,1,42 --scenes real,balanced,sec_heavy,urg_heavy,nor_heavy --steps 50 --out_dir results
```

Or:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_baselines.ps1
```

For a fair configuration-only comparison, use a shared router to determine the
served channel and let each baseline configure only `m,n`:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_baselines.ps1 `
  -FormulaMode calibrated `
  -ChannelMode target `
  -OutDir <PROJECT_ROOT>\paper_outputs\baseline_formula_calibrated_cfg_only_target_full
```

`-ChannelMode policy` keeps each baseline's original channel heuristic.
`-ChannelMode target` uses the unified target-channel rule and is recommended
when comparing only resource-configuration capability against external papers.

The outputs are:

- `results/by_seed.csv`
- `results/summary.csv`
- `results/config.json`

## Notes

These baselines are reproducible approximations suitable for controlled comparison. If the exact equations from the original papers are required, replace the scoring functions in:

- `baselines/medge_chain_style.py`
- `baselines/mc_dsc_style.py`
