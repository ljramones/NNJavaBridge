package org.dynamisengine.nn.bridge;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;

import org.dynamisengine.nn.formats.Gguf;
import org.dynamisengine.nn.formats.TensorType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class GgufWriterTest {
    @TempDir
    Path directory;

    @Test
    void writesMetadataAndAlignedTensorsThatNNJavasReaderReadsBack() throws Exception {
        var metadata = new LinkedHashMap<String, GgufWriter.Value>();
        metadata.put("general.architecture", GgufWriter.Value.string("llama"));
        metadata.put("llama.block_count", GgufWriter.Value.u32(32));
        metadata.put("llama.rope.freq_base", GgufWriter.Value.f32(500_000f));
        metadata.put("tokenizer.ggml.add_bos_token", GgufWriter.Value.bool(true));
        metadata.put("tokenizer.ggml.tokens", GgufWriter.Value.strings(List.of("a", "ü", "<|eot_id|>")));
        metadata.put("tokenizer.ggml.token_type", GgufWriter.Value.i32s(List.of(1, 1, 3)));
        byte[] blocks = new byte[2 * 144];
        for (int i = 0; i < blocks.length; i++) {
            blocks[i] = (byte) (i * 7);
        }
        blocks[0] = 0; // keep the FP16 scales finite
        blocks[1] = 0x3c;
        blocks[144] = 0;
        blocks[145] = 0x3c;
        var tensors = List.of(new GgufWriter.Tensor("norm", 1, 5, 0, LlamaExport.f32(new float[]{1, 2, 3, 4, 5})),
                new GgufWriter.Tensor("matrix", 2, 256, 12, MemorySegment.ofArray(blocks)));
        Path file = directory.resolve("out.gguf");
        GgufWriter.write(file, metadata, tensors);

        try (var gguf = Gguf.open(file)) {
            var m = gguf.metadata();
            assertEquals("llama", m.get("general.architecture"));
            assertEquals(32L, ((Number) m.get("llama.block_count")).longValue());
            assertEquals(500_000f, ((Number) m.get("llama.rope.freq_base")).floatValue());
            assertEquals(true, m.get("tokenizer.ggml.add_bos_token"));
            assertEquals(List.of("a", "ü", "<|eot_id|>"), m.get("tokenizer.ggml.tokens"));
            assertEquals(List.of(1L, 1L, 3L), ((List<?>) m.get("tokenizer.ggml.token_type")).stream().map(v -> ((Number) v).longValue()).toList());
            var norm = gguf.tensors().get("norm");
            assertEquals(TensorType.F32, norm.type());
            assertEquals(List.of(5L), norm.shape());
            assertArrayEquals(new float[]{1, 2, 3, 4, 5}, gguf.data("norm").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));
            var matrix = gguf.tensors().get("matrix");
            assertEquals(TensorType.Q4_K, matrix.type());
            assertEquals(List.of(2L, 256L), matrix.shape());
            assertArrayEquals(blocks, gguf.data("matrix").toArray(ValueLayout.JAVA_BYTE));
        }
    }

    @Test
    void rejectsDataThatDoesNotMatchItsEncoding() {
        assertThrows(IllegalArgumentException.class, () -> new GgufWriter.Tensor("m", 2, 256, 12, MemorySegment.ofArray(new byte[100])));
        assertThrows(IllegalArgumentException.class, () -> new GgufWriter.Tensor("m", 2, 100, 14, MemorySegment.ofArray(new byte[420])));
        assertThrows(IllegalArgumentException.class, () -> GgufWriter.Value.u32(-1));
    }

    @Test
    void interleaveInvertsNNJavasSplitHalfRows() {
        int heads = 2, headDim = 4, rowBytes = 3;
        byte[] gguf = new byte[heads * headDim * rowBytes];
        for (int i = 0; i < gguf.length; i++) {
            gguf[i] = (byte) i;
        }
        byte[] split = new byte[gguf.length];
        for (int head = 0; head < heads; head++)
            for (int part = 0; part < 2; part++)
                for (int i = 0; i < headDim / 2; i++) {
                    System.arraycopy(gguf, (head * headDim + 2 * i + part) * rowBytes, split, (head * headDim + part * headDim / 2 + i) * rowBytes, rowBytes);
                }
        assertArrayEquals(gguf, LlamaExport.interleave(MemorySegment.ofArray(split), heads, headDim).toArray(ValueLayout.JAVA_BYTE));
    }
}
