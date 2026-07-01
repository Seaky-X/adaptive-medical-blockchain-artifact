# FISCO BCOS Wrapper Integration

This note explains how to connect the current RL + dynamic main-channel scheduler
to a wrapped FISCO BCOS deployment without changing the training-side interface.

## What Changed

The training code can now use:

- `--prototype_chain_backend fisco_bcos`

This selects `FiscoBcosBackend`, which is a named specialization of
[RealChainBackend](/<WORKSPACE>/chain/backends.py).
It still speaks the same five RL bridge RPCs:

- `rl_reset`
- `rl_ingestTxs`
- `rl_getTxPoolSnapshot`
- `rl_onBlockSelected`
- `rl_runConsensusRound`

The difference is on the server side:

- [fisco_bcos_bridge.py](/<WORKSPACE>/chain/fisco_bcos_bridge.py)
  exposes the RL bridge RPCs, observes a FISCO BCOS node via JSON-RPC,
  and wraps the observations into the backend format.

## Recommended Architecture

```text
RL policy
  -> FiscoBcosBackend
  -> RL bridge RPC (this repo)
  -> FISCO BCOS wrapper service
  -> FISCO BCOS node / consortium chain
```

The RL side still decides:

- main channel
- committee size `m_t`
- block size `n_t`

The wrapper service is responsible for:

- keeping the RL-visible mempool
- building the round committee for the selected main channel only
- running leader rotation logic
- computing VRF-style leader selection metadata
- returning consensus telemetry
- attaching observed FISCO chain fields

## FISCO BCOS Mapping

Current wrapper observations:

- `getBlockNumber`
- `getPendingTxSize`
- `getSealerList`
- `getGroupPeers`
- `getPbftView`
- `getConsensusStatus` (optional)

These are used to populate:

- observed chain height
- validator / sealer candidate pool
- PBFT view diagnostics
- pending size diagnostics

## VRF + Leader Rotation

Yes, the `VRF + leader` design can be implemented together with FISCO BCOS,
but not by replacing the underlying FISCO PBFT engine in this project.

The practical split is:

1. **Underlying chain layer**
   FISCO BCOS still provides the real consortium-chain networking and PBFT-style
   block execution environment.

2. **Wrapper control layer**
   The RL wrapper performs:
   - committee recruitment for the selected main channel
   - backup filling
   - VRF-style leader ranking inside the recruited committee
   - next-leader rotation

3. **Training / evaluation layer**
   The RL environment consumes the wrapper telemetry and stays unchanged.

That means the current integration is best described as:

- **FISCO BCOS-backed leader-BFT wrapper**

rather than:

- replacing the native FISCO BCOS consensus implementation itself

## Current Limitation

The current wrapper supports two modes:

1. `observe_only`
   - pulls live chain observations from FISCO BCOS
   - returns committee / VRF / leader telemetry
   - does not submit selected transactions on-chain

2. `contract_submit`
   - expects either:
     - `signed_transaction_data` in `decision_meta`, or
     - an external signer hook that returns `signed_transaction_data`
   - submits the signed transaction through FISCO BCOS JSON-RPC
   - polls `getTransactionReceipt`
   - returns receipt-backed commit telemetry

The returned field:

- `fisco_wrapper_commit_mode`

marks the active mode explicitly.

## Next Step Toward Full Real-Chain Execution

To move from observe-only to full execute/train:

1. map selected RL transactions to a FISCO BCOS application contract
2. let an external signer service use the FISCO SDK / certificates to produce `signed_transaction_data`
3. return that signed payload to the bridge
4. let the bridge submit and poll the receipt
5. return receipt-backed commit status and block hash as the primary reward source

The repository now includes a minimal recorder contract template:

- [RLConsensusRecorder.sol](../contracts/RLConsensusRecorder.sol)

The bridge sends the signer hook a `contract_intent` object for each round:

```json
{
  "intent": "rl_round_commit",
  "payload_hash": "0x...",
  "round_id": 0,
  "channel": "SEC",
  "selected_m": 6,
  "selected_n": 80,
  "used_n": 65,
  "recommended_method": "recordRound(bytes32,uint256,string,uint256,uint256,uint256)"
}
```

Your signer service should encode and sign a call to:

```solidity
recordRound(bytes32 payloadHash, uint256 roundId, string channel, uint256 selectedM, uint256 selectedN, uint256 usedN)
```

and return:

```json
{
  "signed_transaction_data": "0x..."
}
```

The bridge then calls FISCO BCOS `sendTransaction`, polls `getTransactionReceipt`,
and uses receipt status `0x0` as the on-chain commit signal.

## Suggested Commands

Run the wrapper in observe-only mode:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fisco_local\start_bridge_observe.ps1 `
  -FiscoRpcEndpoint http://127.0.0.1:8545/ `
  -SubmitMode observe_only
```

Run signer-hook proxy. In real execution, replace `SIGNER_COMMAND` with a FISCO SDK
signing command/service that reads the JSON payload from stdin and returns JSON with
`signed_transaction_data`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fisco_local\start_signer_hook_proxy.ps1 `
  -SignerCommand "SIGNER_COMMAND"
```

Run the bridge in contract-submit mode:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fisco_local\start_bridge_contract_submit.ps1 `
  -FiscoRpcEndpoint http://127.0.0.1:8545/ `
  -SignerHookEndpoint http://127.0.0.1:28546/
```

Run a receipt-backed final test:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fisco_local\run_final_test_contract_submit.ps1 `
  -Selector best_proto `
  -ValidatorCount 11 `
  -MMin 4 `
  -MMax 11 `
  -SceneCount 1
```

Expected contract-submit metrics when the signer is working:

- `eval_chain_submit_attempt_rate = 1.0`
- `eval_chain_submit_success_rate = 1.0`
- `eval_chain_observed_commit_rate = 1.0`
- `eval_chain_last_fisco_block > 0`

Run training in shadow mode against the wrapper:

```powershell
python rl/train_rl_ppo_single_global.py `
  --prototype_finetune 1 `
  --prototype_chain_backend fisco_bcos `
  --prototype_chain_rpc_endpoint http://127.0.0.1:28545 `
  --prototype_chain_id fisco_bcos `
  --prototype_chain_execution_mode shadow `
  --prototype_chain_reset_policy session `
  --prototype_chain_shadow_consensus_rpc 1
```

For paper experiments, use the scripts under `scripts\paper_experiments`.
They call the same final-test path while changing only the baseline, ablation,
or robustness settings.

