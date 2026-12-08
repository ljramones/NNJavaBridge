# Bridge gap: NNJava 0.1.0 and ExpressoInference 0.1.0

No model representation is supported by both products today. The bridge therefore ships translation and diagnostics, and `NNJavaBridge.open` reports every difference instead of returning an engine model. This page records what is missing and the smallest extensions that would close the gap. Each extension needs approval because it adds a quantizer, an architecture feature or a serialization path.

## What each side supports

| Aspect | ExpressoInference opens | NNJava builds, trains or loads |
|---|---|---|
| Geometry | Llama 3.1 8B only: 32 blocks, width 4096, FFN 14,336, 32 query / 8 KV heads, vocabulary 128,256, RoPE base 500,000 | Any Llama-style geometry, including the 8B one |
| Rotary embedding | Llama 3.1 frequency factors (`rope_freqs.weight`, 64 F32 values) | Plain RoPE. `LlamaConfig` has no frequency factors; the GGUF loader rejects RoPE scaling and the extra tensor |
| Matrix storage | GGML Q4_K (type 12), with Q6_K (type 14) for the output head and some `attn_v` / `ffn_down` matrices | Trainable FP32 (also FP16, BF16); Q4_0 for inference-only loading |
| Container | A GGUF file passed to `LlamaModel.open(Path, capacity)` | No GGUF writer; NNJava's own archives. Reads GGUF and safetensors |
| Tokenizer | GGUF `gpt2` / `llama-bpe` vocabulary, merges and token types; BOS 128000, EOS 128009 | BOS and EOS IDs in `LlamaConfig`; tokenizer assets are separate |
| Q/K row order | GGUF interleaved rotary rows | Split halves. The bridge marks these tensors; reordering whole rows is exact |

## Measured with the bridge

| Input | Result |
|---|---|
| NNJava `LlamaConfig` with the exact 8B geometry and Llama 3.1 special tokens | 4 categories, no geometry or layout differences: `ROPE_FACTORS` 1, `WEIGHT_ENCODING` 226 (every matrix is FP32 where Q4_K or Q6_K is required; the 65 norms already match as F32), `TOKENIZER` 5 (vocabulary, merges, token types, model and pre-tokenizer data are absent), `WEIGHT_TRANSFER` 1 |
| Small NNJava Llama model after one AdamW training update | Adds `ARCHITECTURE` findings (geometry) to the categories above; `open` throws `UnsupportedModelException` with the grouped list |
| The engine's checkpoint (SHA-256 `667b0c19…`) read through NNJava's GGUF reader | Matches the bridge's description of the engine in every metadata key and in all 292 tensor names, shapes and types. NNJava's `GgufLlamaCheckpoint` rejects it: "Llama GGUF tensor count differs from configuration" (the Llama 3.1 `rope_freqs.weight` tensor). Its Q4_K and Q6_K matrices would be rejected next |

The engine accepts the same checkpoint in ExpressoInference's `PackedQuestionsHardwareTest`, so the bridge's description agrees with the engine's own check on that file.

## Smallest extensions, in increasing size

**A. NNJava-loaded 8B weights through the engine (no new quantizer).** This is the narrowest path that runs a model through the bridge and compares it with a direct load.

1. NNJava: represent Llama 3.1 rotary frequency factors (`LlamaConfig` field, attention support, GGUF loader accepts `rope_freqs.weight`). This is a framework architecture feature.
2. NNJava: keep the original Q4_K and Q6_K blocks when loading a GGUF (a decoder for NNJava's own forward pass, plus retention of the encoded bytes).
3. Bridge: write a GGUF from the NNJava model's configuration, tokenizer data and retained blocks, re-interleaving Q/K rows, then call `LlamaModel.open`. An additive in-memory weight source in ExpressoInference could replace the file writer.

Comparison rule: the engine's logits from the bridged model must equal the direct load of the same checkpoint byte for byte, because the bytes are identical. This path does not cover weights that NNJava has changed.

**B. NNJava-modified 8B weights (for example LoRA-merged).** Extension A plus a Q4_K / Q6_K encoder in the bridge. Compare against NNJava's own forward pass with the engine's established gate: maximum absolute logit difference at most 1, RMS at most 0.15, KL at most 0.01 nats, and each top token within the other's top five.

**C. Any NNJava-trained Llama.** Extension B plus generalizing the engine's fixed Metal graph (`MetalGraph` geometry constants and the tuned 8B routes). This is an engine architecture change with performance work, outside a bridge.

## Classpath note

NNJava builds against Vectrix 5.0.0-alpha.2 (`vectrix-core`). The engine runs on DynamisGPU 1.17.1, whose kernels use `vectrix-ml` 4.1.0. A combined classpath resolves `vectrix-core` 5.0.0-alpha.2 together with `vectrix-ml` 4.1.0. The bridge does not execute the engine yet, so that combination is unqualified. Before extension A runs the engine from an NNJava process, qualify it: the engine's logits on this classpath must equal its qualified capture byte for byte. Otherwise the engine needs a separate process.
