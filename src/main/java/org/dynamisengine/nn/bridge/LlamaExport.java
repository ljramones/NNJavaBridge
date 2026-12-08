package org.dynamisengine.nn.bridge;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.dynamisengine.nn.pretrained.LlamaConfig;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

/** Writes a translated NNJava Llama model as the engine's GGUF mapping. Uses no engine classes. */
final class LlamaExport {
    /** Tensor bytes by NNJava name, in NNJava's row order: FP32 values, or the GGML blocks of a frozen matrix. */
    interface Source {
        MemorySegment tensor(String nnjavaName);
    }

    private static final Set<String> TOKEN_IDS = Set.of("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.unknown_token_id", "tokenizer.ggml.seperator_token_id", "tokenizer.ggml.padding_token_id");

    private LlamaExport() {
    }

    static Source of(CausalLanguageModel model) {
        var parameters = model.namedParameters();
        var frozen = model.namedFrozenWeights();
        return name -> {
            var weights = frozen.get(name);
            if (weights != null) {
                return weights.encodedBlocks();
            }
            var parameter = parameters.get(name);
            if (parameter == null) {
                throw new IllegalArgumentException("Model has no tensor " + name);
            }
            return f32(parameter.value().toFloatArray());
        };
    }

    static void write(Path target, String name, LlamaConfig config, ModelTranslation translation, Source source) throws IOException {
        var metadata = new LinkedHashMap<String, GgufWriter.Value>();
        metadata.put("general.architecture", GgufWriter.Value.string(ExpressoTarget.ARCHITECTURE));
        metadata.put("general.type", GgufWriter.Value.string("model"));
        metadata.put("general.name", GgufWriter.Value.string(name));
        metadata.put("llama.block_count", GgufWriter.Value.u32(config.blockCount()));
        metadata.put("llama.context_length", GgufWriter.Value.u32(config.contextLength()));
        metadata.put("llama.embedding_length", GgufWriter.Value.u32(config.modelWidth()));
        metadata.put("llama.feed_forward_length", GgufWriter.Value.u32(config.hiddenWidth()));
        metadata.put("llama.attention.head_count", GgufWriter.Value.u32(config.queryHeads()));
        metadata.put("llama.attention.head_count_kv", GgufWriter.Value.u32(config.keyValueHeads()));
        metadata.put("llama.rope.freq_base", GgufWriter.Value.f32((float) config.rotaryBase()));
        metadata.put("llama.attention.layer_norm_rms_epsilon", GgufWriter.Value.f32(config.epsilon()));
        metadata.put("general.file_type", GgufWriter.Value.u32(ExpressoTarget.FILE_TYPE));
        metadata.put("llama.vocab_size", GgufWriter.Value.u32(config.vocabularySize()));
        metadata.put("llama.rope.dimension_count", GgufWriter.Value.u32(config.modelWidth() / config.queryHeads()));
        for (var entry : translation.metadata().entrySet()) {
            if (entry.getKey().startsWith("tokenizer.")) {
                metadata.put(entry.getKey(), typed(entry.getKey(), entry.getValue()));
            }
        }
        metadata.put("general.quantization_version", GgufWriter.Value.u32(ExpressoTarget.QUANTIZATION_VERSION));

        var tensors = new ArrayList<GgufWriter.Tensor>();
        int headDim = config.modelWidth() / config.queryHeads();
        for (var required : ExpressoTarget.tensors().values()) {
            var tensor = translation.tensors().get(required.name());
            MemorySegment data;
            if (required.name().equals(NNJavaTranslator.ROPE_FREQUENCIES)) {
                float[] factors = new float[config.rotaryFrequencyFactors().size()];
                for (int i = 0; i < factors.length; i++) {
                    factors[i] = config.rotaryFrequencyFactors().get(i);
                }
                data = f32(factors);
            } else {
                data = source.tensor(tensor.source());
                if (tensor.interleaveRotaryRows()) {
                    int heads = required.name().endsWith(".attn_q.weight") ? config.queryHeads() : config.keyValueHeads();
                    data = interleave(data, heads, headDim);
                }
            }
            tensors.add(new GgufWriter.Tensor(required.name(), tensor.rows(), tensor.cols(), tensor.ggmlType(), data));
        }
        GgufWriter.write(target, metadata, tensors);
    }

    /** NNJava's split-half rotary rows back to GGUF's interleaved order; whole rows move, so it is exact. */
    static MemorySegment interleave(MemorySegment rows, int heads, int headDim) {
        long rowBytes = rows.byteSize() / ((long) heads * headDim);
        int half = headDim / 2;
        var out = MemorySegment.ofArray(new byte[Math.toIntExact(rows.byteSize())]);
        for (int head = 0; head < heads; head++) {
            for (int part = 0; part < 2; part++) {
                for (int i = 0; i < half; i++) {
                    long source = (long) (head * headDim + part * half + i) * rowBytes;
                    long target = (long) (head * headDim + 2 * i + part) * rowBytes;
                    MemorySegment.copy(rows, source, out, target, rowBytes);
                }
            }
        }
        return out;
    }

    private static GgufWriter.Value typed(String key, Object value) {
        if (value instanceof String text) {
            return GgufWriter.Value.string(text);
        }
        if (value instanceof Boolean flag) {
            return GgufWriter.Value.bool(flag);
        }
        if (value instanceof Float || value instanceof Double) {
            return GgufWriter.Value.f32(((Number) value).floatValue());
        }
        if (value instanceof Number number) {
            return TOKEN_IDS.contains(key) || number.longValue() >= 0 ? GgufWriter.Value.u32(number.longValue())
                    : GgufWriter.Value.i32(number.intValue());
        }
        if (value instanceof List<?> list) {
            if (list.stream().allMatch(String.class::isInstance)) {
                return GgufWriter.Value.strings(list.stream().map(String.class::cast).toList());
            }
            if (list.stream().allMatch(Number.class::isInstance)) {
                return GgufWriter.Value.i32s(list.stream().map(Number.class::cast).toList());
            }
        }
        throw new IllegalArgumentException("Unsupported tokenizer metadata " + key);
    }

    static MemorySegment f32(float[] values) {
        var buffer = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN);
        buffer.asFloatBuffer().put(values);
        return MemorySegment.ofArray(buffer.array());
    }

    static Map<String, Object> copy(Map<String, Object> tokenizer) {
        return java.util.Collections.unmodifiableMap(new LinkedHashMap<>(tokenizer));
    }
}
