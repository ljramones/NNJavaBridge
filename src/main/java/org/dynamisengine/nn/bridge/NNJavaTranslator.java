package org.dynamisengine.nn.bridge;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.dynamisengine.nn.formats.TensorDescriptor;
import org.dynamisengine.nn.formats.TensorFile;
import org.dynamisengine.nn.pretrained.LlamaConfig;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

/**
 * Translates NNJava Llama models and NNJava's view of GGUF files into the engine's GGUF naming.
 *
 * <p>The name mapping is the inverse of the one {@code GgufLlamaCheckpoint} applies when NNJava loads a GGUF file,
 * so a model loaded from GGUF translates back to the same names.
 */
public final class NNJavaTranslator {
    /**
     * Shape and storage of one NNJava tensor.
     *
     * @param ggmlType the GGML type holding the values unchanged, or -1 if GGUF has none
     * @param exportable true if the bytes to write are available (FP32 values, or frozen blocks retained at import)
     */
    public record ParameterInfo(long[] shape, String storage, int ggmlType, boolean exportable) {
        public ParameterInfo {
            shape = shape.clone();
        }

        /** A floating-point parameter as NNJava stores it. */
        public ParameterInfo(long[] shape, String storage) {
            this(shape, storage, ggmlTypeOf(storage), ggmlTypeOf(storage) >= 0);
        }
    }

    static final String ROPE_FREQUENCIES = "rope_freqs.weight";

    private NNJavaTranslator() {
    }

    /** NNJava parameter name for a GGUF tensor name of the engine's mapping, or null. Inverse of {@link #ggufName}. */
    public static String nnjavaName(String ggufName) {
        switch (ggufName) {
            case "token_embd.weight":
                return "embedding.weight";
            case "output_norm.weight":
                return "finalNorm.weight";
            case "output.weight":
                return "output.weight";
            default:
                break;
        }
        if (!ggufName.startsWith("blk.")) {
            return null;
        }
        int dot = ggufName.indexOf('.', 4);
        String index = ggufName.substring(4, dot), rest = ggufName.substring(dot + 1);
        String suffix = switch (rest) {
            case "attn_norm.weight" -> "attentionNorm.weight";
            case "ffn_norm.weight" -> "feedForwardNorm.weight";
            case "attn_q.weight" -> "attention.query.weight";
            case "attn_k.weight" -> "attention.key.weight";
            case "attn_v.weight" -> "attention.value.weight";
            case "attn_output.weight" -> "attention.output.weight";
            case "ffn_gate.weight" -> "feedForward.gate.weight";
            case "ffn_up.weight" -> "feedForward.up.weight";
            case "ffn_down.weight" -> "feedForward.down.weight";
            default -> null;
        };
        return suffix == null || index.isEmpty() || !index.chars().allMatch(Character::isDigit) ? null : "block" + index + "." + suffix;
    }

    /** GGUF tensor name for an NNJava Llama parameter name, or null if the engine's mapping has no such tensor. */
    public static String ggufName(String nnjavaName) {
        switch (nnjavaName) {
            case "embedding.weight":
                return "token_embd.weight";
            case "finalNorm.weight":
                return "output_norm.weight";
            case "output.weight":
                return "output.weight";
            default:
                break;
        }
        if (!nnjavaName.startsWith("block")) {
            return null;
        }
        int dot = nnjavaName.indexOf('.');
        String index = nnjavaName.substring(5, dot), rest = nnjavaName.substring(dot + 1);
        if (index.isEmpty() || !index.chars().allMatch(Character::isDigit)) {
            return null;
        }
        String suffix = switch (rest) {
            case "attentionNorm.weight" -> "attn_norm.weight";
            case "feedForwardNorm.weight" -> "ffn_norm.weight";
            case "attention.query.weight" -> "attn_q.weight";
            case "attention.key.weight" -> "attn_k.weight";
            case "attention.value.weight" -> "attn_v.weight";
            case "attention.output.weight" -> "attn_output.weight";
            case "feedForward.gate.weight" -> "ffn_gate.weight";
            case "feedForward.up.weight" -> "ffn_up.weight";
            case "feedForward.down.weight" -> "ffn_down.weight";
            default -> null;
        };
        return suffix == null ? null : "blk." + Integer.parseInt(index) + "." + suffix;
    }

    /** Parameters and frozen quantized matrices of a built NNJava model, as the model currently holds them. */
    public static Map<String, ParameterInfo> parameters(CausalLanguageModel model) {
        var result = new LinkedHashMap<String, ParameterInfo>();
        model.namedParameters().forEach((name, parameter) ->
                result.put(name, new ParameterInfo(parameter.value().shape().dimensions(), storage(parameter.value().dtype()))));
        model.namedFrozenWeights().forEach((name, weights) -> {
            var spec = weights.specification();
            int type = ExpressoTarget.ggmlType(spec.format().name());
            result.put(name, new ParameterInfo(new long[]{spec.rows(), spec.columns()}, "NNJava frozen " + spec.format(), type,
                    weights.retainsEncodedBlocks()));
        });
        return result;
    }

    /** Parameters that NNJava allocates when it builds the configuration (trainable FP32), without allocating them. */
    public static Map<String, ParameterInfo> declaredParameters(LlamaConfig config) {
        var result = new LinkedHashMap<String, ParameterInfo>();
        for (Map.Entry<String, Shape> entry : config.definition().parameterShapes().entrySet()) {
            result.put(entry.getKey(), new ParameterInfo(entry.getValue().dimensions(), storage(DType.FP32)));
        }
        return result;
    }

    /** Translates an NNJava Llama configuration and its parameters into the engine's GGUF naming. */
    public static ModelTranslation translate(String origin, LlamaConfig config, Map<String, ParameterInfo> parameters) {
        return translate(origin, config, parameters, Map.of());
    }

    /**
     * As {@link #translate(String, LlamaConfig, Map)}, adding the checkpoint's {@code tokenizer.*} metadata (for example
     * {@code GgufLlamaCheckpoint.tokenizerMetadata()}).
     */
    public static ModelTranslation translate(String origin, LlamaConfig config, Map<String, ParameterInfo> parameters,
                                             Map<String, Object> tokenizer) {
        var metadata = new LinkedHashMap<String, Object>();
        metadata.put("general.architecture", "llama");
        metadata.put("llama.block_count", (long) config.blockCount());
        metadata.put("llama.embedding_length", (long) config.modelWidth());
        metadata.put("llama.feed_forward_length", (long) config.hiddenWidth());
        metadata.put("llama.attention.head_count", (long) config.queryHeads());
        metadata.put("llama.attention.head_count_kv", (long) config.keyValueHeads());
        metadata.put("llama.rope.dimension_count", (long) (config.modelWidth() / config.queryHeads()));
        metadata.put("llama.vocab_size", (long) config.vocabularySize());
        metadata.put("llama.context_length", (long) config.contextLength());
        metadata.put("llama.attention.layer_norm_rms_epsilon", (double) config.epsilon());
        metadata.put("llama.rope.freq_base", config.rotaryBase());
        config.bosTokenId().ifPresent(id -> metadata.put("tokenizer.ggml.bos_token_id", (long) id));
        metadata.put("nnjava.eos_token_ids", List.copyOf(config.eosTokenIds()));
        tokenizer.forEach((key, value) -> {
            if (!key.startsWith("tokenizer.")) {
                throw new IllegalArgumentException("Not tokenizer metadata: " + key);
            }
            metadata.put(key, value);
        });
        var tensors = new LinkedHashMap<String, TranslatedTensor>();
        for (var entry : parameters.entrySet()) {
            String gguf = ggufName(entry.getKey());
            long[] shape = entry.getValue().shape();
            long rows = shape.length == 1 ? 1 : shape[0], cols = shape[shape.length - 1];
            boolean rotary = gguf != null && (gguf.endsWith(".attn_q.weight") || gguf.endsWith(".attn_k.weight"));
            var info = entry.getValue();
            tensors.put(gguf == null ? "?" + entry.getKey() : gguf, new TranslatedTensor(gguf, entry.getKey(), rows, cols,
                    info.storage(), info.ggmlType(), rotary, info.exportable()));
        }
        if (!config.rotaryFrequencyFactors().isEmpty()) {
            tensors.put(ROPE_FREQUENCIES, new TranslatedTensor(ROPE_FREQUENCIES, "LlamaConfig.rotaryFrequencyFactors", 1,
                    config.rotaryFrequencyFactors().size(), "NNJava configuration F32", ExpressoTarget.GGML_F32, false, true));
        }
        return new ModelTranslation(origin, true, metadata, tensors);
    }

    /** Describes a GGUF file as NNJava's container reader exposes it, without loading weights. */
    public static ModelTranslation translate(String origin, TensorFile gguf) {
        var tensors = new LinkedHashMap<String, TranslatedTensor>();
        for (TensorDescriptor descriptor : gguf.tensors().values()) {
            List<Long> shape = descriptor.shape();
            long rows = shape.size() == 1 ? 1 : shape.getFirst(), cols = shape.getLast();
            tensors.put(descriptor.name(), new TranslatedTensor(descriptor.name(), descriptor.name(), rows, cols,
                    descriptor.type().name(), ExpressoTarget.ggmlType(descriptor.type().name()), false, true));
        }
        return new ModelTranslation(origin, false, gguf.metadata(), tensors);
    }

    private static String storage(DType type) {
        return "NNJava " + type.name();
    }

    static int ggmlTypeOf(String storage) {
        return switch (storage) {
            case "NNJava FP32" -> ExpressoTarget.GGML_F32;
            case "NNJava FP16" -> 1;
            case "NNJava BF16" -> 30;
            default -> -1;
        };
    }
}
