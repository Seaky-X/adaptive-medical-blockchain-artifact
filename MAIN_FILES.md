# Main Files for Reproduction

This package keeps only the files needed to reproduce the paper experiments.
The project is organized around four runnable layers.

The Python-only layers can be run directly after installing dependencies. The
FISCO-BCOS closed-loop layer requires an external live FISCO-BCOS deployment,
a deployed recorder contract, and a signer hook.

## 1. PPO Training and Final Testing

- `src/rl/train_rl_ppo_single_global.py`
  Main entry for PPO training, checkpoint evaluation, and final-test execution.
- `src/rl/ppo.py`
  PPO policy, value function, action heads, and update logic.
- `src/env/blockchain_env.py`
  MDP environment, three-pool transaction state, reward computation, and
  execution feedback.
- `src/env/physionet2012.py`
  PhysioNet-style dataset loading and transaction generation.

## 2. Dynamic Blockchain Backend

- `src/chain/backends.py`
  Backend factory and common backend interface used by training and final tests.
- `src/chain/adapters.py`
  Adapter definitions for transaction pools and consensus execution.
- `src/chain/action_mapping.py`
  Maps policy actions to channel, committee size, and block size.
- `src/chain/prototype.py`
  Local prototype backend used for controlled training/evaluation.
- `src/chain/prototype_runner.py`
  Prototype experiment runner used by periodic validation.
- `src/chain/runtime/`
  Runtime utilities for local chain simulation and transaction sources.

## 3. FISCO-BCOS Closed-Loop Validation

- `src/chain/fisco_bcos_bridge.py`
  JSON-RPC bridge between the RL final-test path, dynamic BFT agent layer, and
  a FISCO-BCOS node.
- `src/chain/dynamic_bft_node_agent.py`
  Local dynamic BFT agent used to emulate first-response committee formation,
  voting evidence, and leader rotation.
- `src/chain/fisco_signer_hook_proxy.py`
  Signer hook proxy for contract-submit validation.
- `src/chain/fisco_console_contract_submitter.py`
  FISCO console-based transaction submitter used by the signer hook.
- `contracts/RLConsensusRecorder.sol`
  Minimal on-chain recorder contract for round-level evidence.

## 4. Paper Experiment Scripts

- `scripts/fisco_local/run_paper_final_train.ps1`
  Reproduces the paper training run.
- `scripts/fisco_local/run_final_test_contract_submit.ps1`
  Runs receipt-backed final validation through the bridge.
- `scripts/fisco_local/start_bridge_observe.ps1`
  Starts the observe-only bridge.
- `scripts/fisco_local/start_bridge_contract_submit.ps1`
  Starts the receipt-backed contract-submit bridge.
- `scripts/fisco_local/start_dynamic_bft_agents_local.ps1`
  Starts local dynamic BFT agents.
- `scripts/fisco_local/start_signer_hook_proxy.ps1`
  Starts the signer hook proxy.
- `scripts/paper_experiments/run_fisco_ablation_suite.ps1`
  Runs fixed-configuration, heuristic-selector, and related ablations.
- `scripts/paper_experiments/run_healthchain_formal_compare.ps1`
  Runs the Healthchain-RL-style external baseline comparison.
- `scripts/paper_experiments/run_external_baseline_compare.ps1`
  Runs reproduced external baselines.
- `scripts/paper_experiments/run_efficiency_boundary_experiments.ps1`
  Runs throughput-resource trade-off experiments.
- `scripts/paper_experiments/run_robustness_grid.ps1`
  Runs robustness experiments under failure, Byzantine ratio, and delay changes.
- `scripts/paper_experiments/run_scalability_grid.ps1`
  Runs candidate-node-scale experiments.
- `scripts/paper_experiments/plot_paper_figures.py`
  Generates paper-ready figures from experiment outputs.

## 5. Baseline Reproductions

- `baselines/`
  Contains isolated reproductions of external baseline methods. These are kept
  separate from `src/` so that the proposed method is not mixed with baseline
  implementations.

## Removed from the Anonymous Package

One-off smoke tests, dashboard tools, early prototype scripts, exploratory
plotting scripts, and deprecated training variants were intentionally excluded.
They were useful during development but are not part of the paper reproduction
path.

