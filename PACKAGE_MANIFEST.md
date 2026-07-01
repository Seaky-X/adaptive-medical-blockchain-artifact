# Package Manifest

This anonymized package was assembled from the cleaned experiment workspace.

Included:

- Current Python source files for environment, PPO training, chain bridge, dynamic BFT agents, and local runtime.
- FISCO-BCOS integration scripts and paper experiment runners.
- Solidity contract for round/evidence recording.
- External baseline reproduction code.
- PhysioNet-style experiment data used by the scripts.
- Paper figures and compact experiment summaries.
- Documentation that separates Python-only reproduction from FISCO-BCOS
  receipt-backed reproduction.

Excluded:

- Python bytecode caches.
- IDE metadata.
- Large model checkpoints.
- Large raw intermediate training logs.
- Local FISCO node directories.
- Personal machine-specific runtime logs.

Reproduction boundary:

- Training, local evaluation, baseline reproduction, ablation orchestration, and
  plotting are self-contained after installing Python dependencies.
- Receipt-backed real-chain validation requires the reviewer to start an
  external FISCO-BCOS network, deploy the recorder contract, and configure the
  signer hook.


