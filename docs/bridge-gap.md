# Bridge coverage: NNJava and ExpressoInference 0.1.0

## Supported: Llama 3.1 8B Instruct Q4_K_M, byte-exact

NNJava loads the checkpoint with `GgufLlamaCheckpoint.load(..., retainEncodedBlocks = true)`. This needs the NNJava change that adds Llama 3.1 rotary factors, Q4_K/Q6_K frozen weights and block retention. The bridge then translates the model:

- **Configuration:** from `LlamaConfig`, including the 64 rotary frequency factors (`rope_freqs.weight`).
- **Tensor names:** NNJava names map to GGUF names, and query/key rows return from NNJava's split-half order to GGUF's interleaved order by whole rows.
- **Weights:** each frozen matrix's retained Q4_K/Q6_K blocks are written unchanged.
- **Tokenizer:** `tokenizer.*` data is written with the GGUF value types the engine reads.

Measured on the M4 Max, 2026-12-08:

| Check | Result |
|---|---|
| NNJava on its GPU backend | Loads the model (226 frozen matrices, 64 factors) and its own forward pass continues the test prompt with " Jupiter" |
| Engine on the exported file vs the original (separate JVM, no NNJava) | Prompt prefill logits (128,256 FP32), 512-token fixture prefill, 8 advancing decode steps: byte-identical. 16 greedy and 16 seeded tokens identical |
| `ExportRoundTripTest` (bridge CI, real checkpoint) | The checkpoint's tensors, in NNJava's names and row order with NNJava's configuration and tokenizer data, export to a file the engine reads with byte-identical logits |

## Not yet supported

| Model | Missing | Smallest extension |
|---|---|---|
| NNJava-modified 8B weights (for example LoRA-merged) | Q4_K/Q6_K encoding of floating-point weights (`WEIGHT_ENCODING`) | A Q4_K/Q6_K encoder in the bridge. Compare with NNJava's own forward pass using the engine's tolerance gate |
| Any other NNJava-trained Llama | The engine's fixed 8B geometry (`ARCHITECTURE`, `TENSOR_LAYOUT`), plus the encoder above | Generalize the engine's Metal graph |
| 8B checkpoints loaded without `retainEncodedBlocks` | The original blocks (`WEIGHT_TRANSFER`) | Load with `retainEncodedBlocks = true` |

## Runtime note

NNJava's GPU backend (DynamisGPU 2.0) and the engine (DynamisGPU 1.17.1) cannot share a JVM today, so export and inference run in separate processes. The engine runs byte-exact with NNJava's Vectrix 5 `vectrix-core` on its classpath. Moving the engine to DynamisGPU 2.0 removes the process boundary.
