# NNJavaBridge 0.1.0

The first release of the optional adapter between NNJava and the ExpressoInference engine. It is distributed as a GitHub Maven bundle, `nnjava-bridge-0.1.0-maven.zip`. Check it against the release's `SHA256SUMS`, then run `sh install.sh`, after installing the bundles listed in its `README.txt`.

## Coordinates and dependencies

- `org.dynamisengine:nnjava-bridge:0.1.0`, JPMS module `org.dynamisengine.nn.bridge`.
- **Depends on:**
  - NNJava 0.1.0 (`nnjava-pretrained`, `nnjava-formats`);
  - ExpressoInference 0.1.0, an optional dependency needed only for `BridgedModel.open`.
- **Runtime:** Vectrix 5.0.0, DynamisGPU 2.0.0 and DynamisMLKernels 0.1.1. NNJava 0.1.0 was built on DynamisMLKernels 0.1.0. The bridge manages both kernel artifacts to 0.1.1, because one process loads one, and 0.1.1 only extends a decode route that is byte-equal to the generic kernel.

## What it does

- **`NNJavaBridge.export`:** writes the engine's GGUF mapping from an NNJava Llama 3.1 8B Instruct Q4_K_M model loaded with `retainEncodedBlocks = true`. It keeps the rotary factors, the original Q4_K/Q6_K blocks and the tokenizer data.
- **`NNJavaBridge.check` and `checkCheckpoint`:** report every difference without writing anything.
- **`BridgedModel.open`:** exports and opens the model in the engine in one call, in the process that built it.
- **Other NNJava models:** get a categorized `UnsupportedModelException`. [docs/bridge-gap.md](bridge-gap.md) lists what is missing.

## Verified

Verified against the released bundles on the 40-core M4 Max runner:
- **`CheckpointBridgeTest`:** the bridged export gives logits and tokens byte-identical to loading the original checkpoint in the engine.
- **`SingleProcessBridgeTest`:** NNJava on its GPU backend, then the bridged engine in the same process, gives byte-identical results too.
