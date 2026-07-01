# Anonymous Reproducibility Package

This repository contains the anonymized code and experiment scripts for a
reinforcement-learning-based adaptive medical consortium blockchain. The
package is organized for peer-review reproducibility and intentionally excludes
local IDE files, cached bytecode, temporary logs, large intermediate training
outputs, and local FISCO-BCOS node directories.

The repository supports layered reproduction:

1. **Python-only reproduction**: PPO training, local/shadow evaluation,
   baseline comparisons, ablations, and plotting can be reproduced from this
   repository after installing Python dependencies.
2. **Local dynamic-BFT reproduction**: dynamic committee formation, voting
   evidence, and VRF-style leader rotation can be reproduced with the included
   local agent scripts.
3. **FISCO-BCOS closed-loop reproduction**: receipt-backed real-chain
   validation additionally requires an external FISCO-BCOS v2.11.0 deployment,
   a deployed recorder contract, and a configured signer hook.

Therefore, the repository provides complete code and scripts for the paper
experiments while keeping the real-chain section explicitly dependent on the
reviewer starting the required FISCO-BCOS environment.

## Repository Layout

- `src/env/`: transaction-pool environment, PhysioNet data loader, reward and blockchain configuration environment.
- `src/rl/`: PPO training, evaluation, action overrides, and Healthchain-style baseline adapter.
- `src/chain/`: dynamic BFT agents, FISCO-BCOS bridge, signer hook, local chain runtime, VRF/PBFT simulation utilities.
- `scripts/fisco_local/`: scripts for local FISCO-BCOS bridge, signer hook, dynamic BFT agents, and final-test execution.
- `scripts/paper_experiments/`: paper experiment suites, ablation runners, result collectors, and plotting scripts.
- `contracts/`: Solidity contract used for recording round-level consensus evidence.
- `baselines/`: standalone reproductions of external baseline styles used in the paper comparison.
- `data/physionet2012/`: data files used by the provided scripts.
- `figures/`: paper figures and plotting outputs.
- `results/`: compact result summaries and representative final-test JSON files.
- `configs/`: training configuration argument snapshots.
- `docs/`: integration notes and consensus method description.

## Environment

Recommended:

- Windows 11 + PowerShell 5+
- Python 3.10
- PyTorch
- NumPy, Pandas, Matplotlib
- FISCO-BCOS v2.11.0 for real-chain validation
- WSL Ubuntu for multi-node FISCO-BCOS deployment

Install Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Quick Smoke Test Without FISCO-BCOS

The training code can run in synthetic/local mode without a live chain. This is
the recommended first check after cloning the repository:

```powershell
python src\rl\train_rl_ppo_single_global.py `
  --data_mode synthetic `
  --episodes 2 `
  --steps_per_ep 5 `
  --model_path outputs\smoke.pt `
  --metrics_csv outputs\smoke_metrics.csv `
  --episode_metrics_csv outputs\smoke_episode_metrics.csv `
  --no_load
```

## Paper Training Example

```powershell
python src\rl\train_rl_ppo_single_global.py `
  --data_mode physionet `
  --set_dir data\physionet2012\set-a `
  --outcomes data\physionet2012\Outcomes-a.txt `
  --model_path outputs\ppo_paper_seed0.pt `
  --metrics_csv outputs\train_metrics_seed0.csv `
  --episode_metrics_csv outputs\train_episode_metrics_seed0.csv `
  --episodes 500 `
  --steps_per_ep 50 `
  --eval_every_ep 20 `
  --prototype_eval_every_ep 20 `
  --prototype_eval_scene_count 5 `
  --prototype_eval_rounds 40 `
  --prototype_finetune 1 `
  --execution_validator_count 31 `
  --m_min 4 `
  --m_max 11 `
  --seed 0
```

## Real-Chain Validation Overview

The real-chain validation is the only part that requires external services. It
uses three layers:

1. FISCO-BCOS nodes provide the underlying consortium-chain execution and receipt observation.
2. Dynamic BFT agents emulate the paper's dynamically selected committee, VRF leader rotation, and vote-certificate evidence.
3. The bridge connects PPO outputs to the dynamic committee layer and records round evidence to FISCO-BCOS.

Typical startup order:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fisco_local\start_dynamic_bft_agents_local.ps1 `
  -Count 31 `
  -StartPort 28600 `
  -BaseDelayMs 4 `
  -JitterMs 15

powershell -ExecutionPolicy Bypass -File scripts\fisco_local\start_signer_hook_proxy.ps1 `
  -ContractAddress <DEPLOYED_CONTRACT_ADDRESS> `
  -RecordMethod v3

powershell -ExecutionPolicy Bypass -File scripts\fisco_local\start_bridge_contract_submit.ps1 `
  -FiscoRpcEndpoint http://127.0.0.1:8545/ `
  -SignerHookEndpoint http://127.0.0.1:28546/ `
  -CommitteeAgentEndpointFile outputs\dynamic_bft_agents\agent_endpoints.txt
```

Then run a final-test smoke:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fisco_local\run_final_test_contract_submit.ps1 `
  -ModelPath outputs\ppo_paper_seed0_best_proto.pt `
  -Selector current `
  -ValidatorCount 31 `
  -SceneCount 1 `
  -FinalStepsPerScene 3 `
  -OutputTag smoke
```

For paper metrics, do not use `-AllowChainMetricFailure`; it is only intended for debugging broken live-chain connectivity.

If a reviewer does not have FISCO-BCOS available, the Python-only experiments
and local dynamic-BFT experiments can still be reproduced. In that case, the
receipt-backed fields such as `eval_chain_submit_success_rate` and
`eval_chain_observed_commit_rate` should be treated as unavailable rather than
failed.

## Paper Experiment Suites

Core ablation suite:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\paper_experiments\run_fisco_ablation_suite.ps1 `
  -Workspace . `
  -Seeds "0,1,42" `
  -SceneCount 5 `
  -FinalStepsPerScene 50 `
  -ValidatorCount 31 `
  -BridgeEndpoint http://127.0.0.1:28545/ `
  -SignerHookEndpoint http://127.0.0.1:28546/
```

Healthchain-style comparison:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\paper_experiments\run_healthchain_formal_compare.ps1 `
  -Workspace . `
  -Seeds "0,1,42" `
  -SceneCount 5 `
  -FinalStepsPerScene 50 `
  -ValidatorCount 31 `
  -BridgeEndpoint http://127.0.0.1:28545/ `
  -SignerHookEndpoint http://127.0.0.1:28546/
```

External baseline reproduction:

```powershell
python baselines\run_baseline_compare.py --help
```

## Notes for Anonymous Review

- This package contains no author names or institution-specific identifiers.
- Local absolute paths from the development machine are not required. Pass
  `-Workspace .` and explicit output paths when running scripts from a fresh
  clone.
- Large model checkpoints and raw intermediate logs are intentionally excluded. Re-run the training commands above to regenerate them.
- FISCO-BCOS multi-machine experiments require both Windows hosts to be on mutually reachable LAN IPs, with P2P ports forwarded from Windows to WSL.


