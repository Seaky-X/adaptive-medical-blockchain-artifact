# Local FISCO-BCOS Validation Setup

This folder contains helper scripts for running a local FISCO-BCOS validation chain and connecting it to the PPO final-test path.

Recommended experiment order on this machine:

1. Train with `local_multinode/shadow`. Do not start FISCO for PPO training.
2. Run a 4-node FISCO smoke chain in WSL Ubuntu.
3. Start `fisco_bcos_bridge.py` from Windows/PyCharm.
4. Run a small `final_test` against the bridge.
5. If stable, rebuild as 7 or 11 nodes. Avoid 31 nodes on this 32GB machine.

## One-Time Prerequisite

Install WSL Ubuntu first. Run PowerShell as Administrator:

```powershell
wsl --install -d Ubuntu
```

Restart Windows if prompted. Then open Ubuntu from the Start menu and create your Linux username.

## Build 4-Node Smoke Chain

In Ubuntu:

```bash
cd /mnt/f/collaboration_260108/backend_refactor_workspace/scripts/fisco_local
bash build_local_fisco.sh 4
```

Start the nodes:

```bash
cd ~/fisco_local_4/nodes/127.0.0.1
bash start_all.sh
```

Check process count:

```bash
ps -ef | grep fisco-bcos | grep -v grep | wc -l
```

## Start Bridge

In Windows PowerShell or PyCharm:

```powershell
<WORKSPACE>\scripts\fisco_local\start_bridge_observe.ps1
```

The bridge listens at:

```text
http://127.0.0.1:28545/
```

## Run Receipt-Backed Final Test

After you have a trained checkpoint, run:

```powershell
<WORKSPACE>\scripts\fisco_local\run_final_test_contract_submit.ps1 `
  -ModelPath <WORKSPACE>\logs\ppo_paper_final_seed0_best_proto.pt `
  -Selector current `
  -ValidatorCount 31 `
  -SceneCount 5 `
  -FinalStepsPerScene 50
```

For the first real-chain check, reduce `SceneCount` and `FinalStepsPerScene`.

## Paper Experiments

Use `scripts\paper_experiments` for formal ablation, robustness, scalability,
and baseline comparison runs. These scripts share the same final-test entry and
write machine-readable summaries under `paper_experiment_outputs`.

## Scale Up

When 4 nodes are stable:

```bash
bash build_local_fisco.sh 7
bash build_local_fisco.sh 11
```

For 11 nodes, align final-test parameters:

```text
--execution_validator_count 11
--m_min 4
--m_max 11
```

Use 31-node dynamic committee experiments through `local_multinode/shadow` or a stronger multi-machine server setup.

