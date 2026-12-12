# NNJavaBridge 0.2.0

The adapter between NNJava and the ExpressoInference engine, moved to the 0.2.0 releases of both. It is distributed as a GitHub Maven bundle, `nnjava-bridge-0.2.0-maven.zip`. Check it against the release's `SHA256SUMS`, then run `sh install.sh`, after installing the bundles listed in its `README.txt`.

## Coordinates and dependencies

- `org.dynamisengine:nnjava-bridge:0.2.0`, JPMS module `org.dynamisengine.nn.bridge`.
- **Depends on:**
  - NNJava 0.2.0 (`nnjava-pretrained`, `nnjava-formats`);
  - ExpressoInference 0.2.0, an optional dependency needed only for `BridgedModel.open`.
- **Runtime:** Vectrix 5.0.0, DynamisGPU 2.1.0 and DynamisMLKernels 0.2.0. NNJava 0.2.0 and ExpressoInference 0.2.0 are both built on DynamisMLKernels 0.2.0 (contract v2), so the bridge manages one kernel version, which one process needs.

## What changed

- The dependencies above, from NNJava 0.1.0, ExpressoInference 0.1.0, DynamisGPU 2.0.0 and DynamisMLKernels 0.1.1.
- The compatibility messages name ExpressoInference 0.2.0. The engine still opens only the Llama 3.1 8B Instruct Q4_K_M GGUF mapping, so what the bridge exports and checks is unchanged; see [docs/bridge-gap.md](bridge-gap.md).
- What the bridge does is unchanged from [0.1.0](release-notes-0.1.0.md).

## Verified

Verified against the released bundles on the 40-core M4 Max runner:
- **`CheckpointBridgeTest`:** the bridged export gives logits and tokens byte-identical to loading the original checkpoint in the engine.
- **`SingleProcessBridgeTest`:** NNJava on its GPU backend, then the bridged engine in the same process, gives byte-identical results too.
