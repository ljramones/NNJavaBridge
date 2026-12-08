package org.dynamisengine.nn.bridge;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.LinkedHashMap;

import org.dynamisengine.nn.formats.Gguf;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

/**
 * The bridge's writer, metadata, tokenizer typing and rotary row translation against the real engine: the checkpoint's
 * tensors, in NNJava's names and split-half row order with NNJava's configuration and tokenizer data, are exported and
 * must give the engine byte-identical logits and the same tokens as the original file.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class ExportRoundTripTest {
    @TempDir
    Path directory;

    @Test
    void exportedLlama31GivesTheEngineTheSameLogitsAsTheOriginal() throws Exception {
        Path original = Path.of(System.getProperty("nnjava.test.gguf"));
        var checkpoint = GgufLlamaCheckpoint.open(original);
        var config = checkpoint.configuration();
        var tokenizer = checkpoint.tokenizerMetadata();
        Path exported = directory.resolve("exported.gguf");
        int headDim = config.modelWidth() / config.queryHeads();
        try (var file = Gguf.open(original)) {
            var parameters = new LinkedHashMap<String, NNJavaTranslator.ParameterInfo>();
            for (var descriptor : file.tensors().values()) {
                String name = NNJavaTranslator.nnjavaName(descriptor.name());
                if (name != null) {
                    long[] shape = descriptor.shape().stream().mapToLong(Long::longValue).toArray();
                    parameters.put(name, new NNJavaTranslator.ParameterInfo(shape, "checkpoint " + descriptor.type(),
                            ExpressoTarget.ggmlType(descriptor.type().name()), true));
                }
            }
            var translation = NNJavaTranslator.translate("NNJava view of the checkpoint", config, parameters, tokenizer);
            var report = CompatibilityReport.check(translation);
            assertTrue(report.supported(), report.describe());
            LlamaExport.write(exported, "exported", config, translation, name -> {
                String gguf = NNJavaTranslator.ggufName(name);
                MemorySegment bytes = file.data(gguf);
                if (gguf.endsWith(".attn_q.weight") || gguf.endsWith(".attn_k.weight")) {
                    int heads = gguf.endsWith(".attn_q.weight") ? config.queryHeads() : config.keyValueHeads();
                    return splitHalf(bytes, heads, headDim); // as GgufLlamaCheckpoint imports them
                }
                return bytes;
            });
        }

        int[] prompt;
        float[] expected, actual;
        int[] expectedTokens, actualTokens;
        try (var model = LlamaModel.open(original, 256); var session = model.session()) {
            prompt = model.tokenizer().encode("The largest planet in our solar system is", true, false);
            expected = session.prefill(prompt);
            session.truncate(0);
            expectedTokens = session.generate(prompt, 8, 0, 117);
        }
        try (var model = LlamaModel.open(exported, 256); var session = model.session()) {
            assertArrayEquals(prompt, model.tokenizer().encode("The largest planet in our solar system is", true, false));
            actual = session.prefill(prompt);
            session.truncate(0);
            actualTokens = session.generate(prompt, 8, 0, 117);
        }
        assertArrayEquals(expected, actual, "prefill logits must be byte-identical");
        assertArrayEquals(expectedTokens, actualTokens);
        assertEquals(50789, actualTokens[0], "\" Jupiter\"");
    }

    private static MemorySegment splitHalf(MemorySegment rows, int heads, int headDim) {
        long rowBytes = rows.byteSize() / ((long) heads * headDim);
        int half = headDim / 2;
        var out = MemorySegment.ofArray(new byte[Math.toIntExact(rows.byteSize())]);
        for (int head = 0; head < heads; head++)
            for (int part = 0; part < 2; part++)
                for (int i = 0; i < half; i++) {
                    MemorySegment.copy(rows, (long) (head * headDim + 2 * i + part) * rowBytes, out, (long) (head * headDim + part * half + i) * rowBytes, rowBytes);
                }
        return out;
    }
}
