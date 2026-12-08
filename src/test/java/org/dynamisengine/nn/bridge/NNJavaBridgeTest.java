package org.dynamisengine.nn.bridge;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;

import org.dynamisengine.nn.pretrained.LlamaConfig;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.training.AdamW;
import org.dynamisengine.nn.training.Losses;
import org.junit.jupiter.api.Test;

class NNJavaBridgeTest {
    /** Llama 3.1 8B geometry and special tokens, as NNJava's LlamaConfig can express them. */
    static final LlamaConfig LLAMA_31_8B = new LlamaConfig(128_256, 4096, 32, 131_072, 32, 8, 14_336, 1e-5f, 500_000,
            false, 128_000, List.of(128_001, 128_008, 128_009));

    @Test
    void namesTranslateOneToOneOntoTheEngineMapping() {
        var translation = NNJavaTranslator.translate("8B", LLAMA_31_8B, NNJavaTranslator.declaredParameters(LLAMA_31_8B));
        assertEquals(291, translation.tensors().size());
        var names = new HashSet<String>();
        for (var tensor : translation.tensors().values()) {
            assertTrue(ExpressoTarget.tensors().containsKey(tensor.name()), tensor.source());
            assertTrue(names.add(tensor.name()), "duplicate " + tensor.name());
            assertEquals(tensor.name().endsWith(".attn_q.weight") || tensor.name().endsWith(".attn_k.weight"), tensor.interleaveRotaryRows());
        }
        var missing = new HashSet<>(ExpressoTarget.tensors().keySet());
        missing.removeAll(names);
        assertEquals(java.util.Set.of("rope_freqs.weight"), missing);
        assertEquals("blk.31.ffn_down.weight", NNJavaTranslator.ggufName("block31.feedForward.down.weight"));
        assertNull(NNJavaTranslator.ggufName("block1.attention.bias"));
    }

    @Test
    void eightBillionGeometryIsolatesTheMissingRepresentations() {
        var report = NNJavaBridge.check("llama-3.1-8b-shaped", LLAMA_31_8B);
        var groups = report.byCategory();
        assertEquals(EnumSet.of(Finding.Category.ROPE_FACTORS, Finding.Category.WEIGHT_ENCODING, Finding.Category.TOKENIZER),
                EnumSet.copyOf(groups.keySet()));
        assertEquals(1, groups.get(Finding.Category.ROPE_FACTORS).size());
        // 7 projections in each of 32 blocks plus the embedding and output head; norms are already F32.
        assertEquals(226, groups.get(Finding.Category.WEIGHT_ENCODING).size());
        assertTrue(groups.get(Finding.Category.WEIGHT_ENCODING).stream().allMatch(f -> f.found().equals("F32 (NNJava FP32)")));
        assertEquals(5, groups.get(Finding.Category.TOKENIZER).size(), report.describe());
        assertFalse(report.supported());
    }

    @Test
    void llama31FactorsAndTokenizerLeaveOnlyTheWeightEncodingOfFloatingPointWeights() {
        var factors = new java.util.ArrayList<Float>();
        for (int i = 0; i < 64; i++) {
            factors.add(i < 20 ? 1f : 8f);
        }
        var config = new LlamaConfig(128_256, 4096, 32, 131_072, 32, 8, 14_336, 1e-5f, 500_000, false, 128_000,
                List.of(128_001, 128_008, 128_009), factors);
        var tokens = java.util.Collections.nCopies(128_256, "t");
        var tokenizer = java.util.Map.<String, Object>of("tokenizer.ggml.model", "gpt2", "tokenizer.ggml.pre", "llama-bpe",
                "tokenizer.ggml.tokens", tokens, "tokenizer.ggml.token_type", java.util.Collections.nCopies(128_256, 1),
                "tokenizer.ggml.merges", List.of("a b"), "tokenizer.ggml.bos_token_id", 128_000L, "tokenizer.ggml.eos_token_id", 128_009L);
        var report = CompatibilityReport.check(NNJavaTranslator.translate("8B FP32", config, NNJavaTranslator.declaredParameters(config), tokenizer));
        assertEquals(EnumSet.of(Finding.Category.WEIGHT_ENCODING), EnumSet.copyOf(report.byCategory().keySet()), report.describe());
        assertEquals(226, report.findings().size());
    }

    @Test
    void trainedNNJavaModelGetsACategorisedDiagnostic() throws Exception {
        var config = new LlamaConfig(64, 16, 2, 32, 4, 2, 32, 1e-5f, 10_000, false, null, List.of());
        try (var context = ExecutionContext.cpu(); var model = config.definition().build(context);
             var optimizer = new AdamW(model.namedParameters(), .01f);
             var tokens = context.tensor(new int[]{1, 2, 3, 4, 5, 6}, Shape.of(1, 6));
             var labels = context.tensor(new int[]{2, 3, 4, 5, 6, 7}, Shape.of(1, 6))) {
            optimizer.zeroGrad();
            try (var tape = context.gradientTape(); var logits = model.forward(tokens); var loss = Losses.crossEntropy(logits, labels)) {
                tape.backward(loss);
            }
            optimizer.step();

            var target = java.nio.file.Files.createTempFile("bridge-test-", ".gguf");
            var failure = assertThrows(UnsupportedModelException.class, () -> NNJavaBridge.export("tiny", model, config, java.util.Map.of(), target));
            java.nio.file.Files.deleteIfExists(target);
            var categories = failure.report().byCategory().keySet();
            assertEquals(EnumSet.of(Finding.Category.ARCHITECTURE, Finding.Category.ROPE_FACTORS, Finding.Category.WEIGHT_ENCODING,
                    Finding.Category.TOKENIZER, Finding.Category.TENSOR_LAYOUT), EnumSet.copyOf(categories), categories.toString());
            String message = failure.getMessage();
            assertTrue(message.startsWith("NNJava model 'tiny': not representable in ExpressoInference 0.1.0"), message);
            assertTrue(message.contains("llama.block_count: found 2, required 32"), message);
            assertTrue(message.contains("rope_freqs.weight: found absent"), message);
            assertTrue(message.contains("required Q4_K"), message);
            assertEquals(failure.report().missingRepresentations().size(), categories.size());
        }
    }
}
