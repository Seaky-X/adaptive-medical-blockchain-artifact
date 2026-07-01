# Paper 5.4 Ablation Experiment Runbook

This runbook keeps the four paper ablations separate from the training curves and
scenario-adaptation experiments.

## Ablation A: fixed m/n and heuristic channel

This covers:

- fixed `m,n`
- no dynamic configuration / heuristic channel

```powershell
powershell -ExecutionPolicy Bypass -File <WORKSPACE>\scripts\paper_experiments\run_fisco_ablation_suite.ps1 `
  -RunName ablation_core_5_4_20260520 `
  -Seeds "0,1,42" `
  -SceneCount 5 `
  -FinalStepsPerScene 50 `
  -ValidatorCount 31 `
  -BridgeEndpoint http://127.0.0.1:28545/ `
  -ChainRpcTimeoutSeconds 90 `
  -SignerHookHealthTimeoutSeconds 10 `
  -PauseSecondsBetweenRuns 5
```

Main rows:

- `proposed_dynamic`
- `fixed_mn_policy_channel`
- `max_pressure_fixed_mn`
- optionally `round_robin_fixed_mn`, `fixed_urg_fixed_mn`, `fixed_nor_fixed_mn`

## Ablation B: no VRF leader rotation

Stop the current bridge, then restart it with `-NoVrf 1`.

```powershell
powershell -ExecutionPolicy Bypass -File <WORKSPACE>\scripts\fisco_local\start_bridge_contract_submit.ps1 `
  -FiscoRpcEndpoint http://127.0.0.1:8545/ `
  -SignerHookEndpoint http://127.0.0.1:28546/ `
  -CommitteeAgentEndpointFile <WORKSPACE>\logs\dynamic_bft_agents\agent_endpoints.txt `
  -CommitteeAgentTimeoutSeconds 2.0 `
  -NoVrf 1
```

Then run only the proposed policy:

```powershell
powershell -ExecutionPolicy Bypass -File <WORKSPACE>\scripts\paper_experiments\run_fisco_ablation_suite.ps1 `
  -RunName ablation_no_vrf_5_4_20260520 `
  -Seeds "0,1,42" `
  -SceneCount 5 `
  -FinalStepsPerScene 50 `
  -ValidatorCount 31 `
  -BridgeEndpoint http://127.0.0.1:28545/ `
  -ChainRpcTimeoutSeconds 90 `
  -SignerHookHealthTimeoutSeconds 10 `
  -PauseSecondsBetweenRuns 5 `
  -SkipFixedMn `
  -SkipMaxPressure `
  -SkipRoundRobin `
  -SkipFixedUrg `
  -SkipFixedNor
```

After this run, restart the normal bridge without `-NoVrf 1`.

## Ablation C: no real-chain feedback

This uses the local multi-node backend for final validation, instead of the
FISCO bridge. It isolates the effect of real-chain observation.

```powershell
powershell -ExecutionPolicy Bypass -File <WORKSPACE>\scripts\paper_experiments\run_no_real_feedback_suite.ps1 `
  -RunName ablation_no_real_feedback_5_4_20260520 `
  -Seeds "0,1,42" `
  -SceneCount 5 `
  -FinalStepsPerScene 50 `
  -ValidatorCount 31
```

## Build 5.4 figures

Replace the paths below with the actual run names if needed.

```powershell
python <WORKSPACE>\scripts\paper_experiments\plot_5_4_ablation_panels.py `
  --core_summary <WORKSPACE>\paper_experiment_outputs\ablation_core_5_4_20260520\ablation_summary.csv `
  --no_vrf_summary <WORKSPACE>\paper_experiment_outputs\ablation_no_vrf_5_4_20260520\ablation_summary.csv `
  --no_real_feedback_summary <WORKSPACE>\paper_experiment_outputs\ablation_no_real_feedback_5_4_20260520\ablation_summary.csv `
  --out_dir <WORKSPACE>\result\paper_results_20260517\01_figures\ablation_5_4
```

Outputs:

- `paper_5_4_ablation_summary.csv`
- `fig_54_ablation_reward_phi_efficiency.png/pdf/svg`
- `fig_54_ablation_used_overdue_commit.png/pdf/svg`
- `fig_54_ablation_vote_certificate_binding.png/pdf/svg`

## Writing rule

Do not claim that chain submission alone proves algorithm superiority. Use:

- reward / Phi / resource efficiency for algorithm effectiveness
- used / overdue for service pressure
- submit / commit / evidence / vote count for live-chain feasibility

