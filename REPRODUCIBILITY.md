# Reproducibility Guide

## What Can Be Reproduced

This package supports the following experiment groups. They are split by the
amount of external infrastructure required.

Python-only or local-backend experiments:

1. PPO training and periodic validation curves.
2. Test-set evaluation under five demand scenarios.
3. Ablation studies for dynamic `m_t/n_t`, channel selection, and local
   feedback variants.
4. External baseline reproduction for Healthchain-style, MEdge-Chain-style,
   and MC-DSC-style comparisons.
5. Paper figure generation from generated or provided compact summaries.

Experiments requiring external FISCO-BCOS services:

1. Receipt-backed real-chain closed-loop validation through FISCO-BCOS, bridge,
   signer hook, and dynamic BFT agents.
2. Real-chain feedback ablations.
3. Real-chain robustness and scalability runs that depend on a live FISCO node
   and contract receipt observation.

## Minimal Local Reproduction

Run the synthetic smoke test in `README.md` first. This verifies Python dependencies and PPO/environment integration without requiring FISCO-BCOS.

After that, run a short PhysioNet-style local evaluation by reducing the number
of episodes and steps in the paper training command. This confirms that the
data loader, three-pool environment, PPO action mapping, and result writers are
working before starting any blockchain services.

## Full Reproduction With FISCO-BCOS

The full real-chain experiment requires infrastructure outside this repository:

- A running FISCO-BCOS v2.11.0 chain.
- The `RLConsensusRecorder` contract deployed.
- The signer hook configured with the deployed contract address.
- Dynamic BFT agents running locally.
- The bridge running in `contract_submit` mode.

Before running paper metrics, verify:

```powershell
Invoke-WebRequest -Uri http://127.0.0.1:28545/ -UseBasicParsing
Invoke-WebRequest -Uri http://127.0.0.1:28546/ -UseBasicParsing
```

The bridge response should indicate:

- `submit_mode = contract_submit`
- `signer_hook_configured = 1`
- `dynamic_bft_agent_configured = 1`
- `fisco_probe_mode = live`

For strict paper metrics, expected final-test chain fields are:

- `eval_chain_submit_success_rate = 1.0`
- `eval_chain_observed_commit_rate = 1.0`
- `eval_chain_dynamic_bft_agent_rate = 1.0`
- `eval_chain_evidence_recorded_rate = 1.0`

These fields only verify that the policy output entered the receipt-backed
FISCO-BCOS validation path. The algorithmic advantage should be evaluated using
reward, channel-match metrics, resource efficiency, backlog/overdue pressure,
and the ablation results.

## Data

The package includes the PhysioNet-style files used by the scripts under `data/physionet2012/`. If your review policy requires excluding redistributed data, remove this directory and replace it with instructions for downloading the official PhysioNet 2012 challenge data.

## Outputs

Generated outputs should be written to `outputs/`, which is ignored by Git. Compact reference summaries are provided under `results/`.

## Reproducibility Boundary

The repository is intended to make the paper experiments reproducible, but the
real-chain section is environment-dependent. Different FISCO-BCOS deployments
may have different receipt latency, networking behavior, and local port
configuration. For this reason, the paper scripts expose `BridgeEndpoint`,
`SignerHookEndpoint`, timeout, seed, scene-count, and step-count parameters
instead of hard-coding a local machine setup.


