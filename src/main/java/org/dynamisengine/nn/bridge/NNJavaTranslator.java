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
    /** Shape and element type of one NNJava parameter. */
    public record ParameterInfo(long[] shape, String storage) {
        public ParameterInfo {
            shape = shape.clone();
        }
    }

    private NNJavaTranslator() {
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

    /** Parameters of a built NNJava model, as the model currently holds them. */
    public static Map<String, ParameterInfo> parameters(CausalLanguageModel model) {
        var result = new LinkedHashMap<String, ParameterInfo>();
        model.namedParameters().forEach((name, parameter) ->
                result.put(name, new ParameterInfo(parameter.value().shape().dimensions(), storage(parameter.value().dtype()))));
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
        var tensors = new LinkedHashMap<String, TranslatedTensor>();
        for (var entry : parameters.entrySet()) {
            String gguf = ggufName(entry.getKey());
            long[] shape = entry.getValue().shape();
            long rows = shape.length == 1 ? 1 : shape[0], cols = shape[shape.length - 1];
            boolean rotary = gguf != null && (gguf.endsWith(".attn_q.weight") || gguf.endsWith(".attn_k.weight"));
            String storage = entry.getValue().storage();
            tensors.put(gguf == null ? "?" + entry.getKey() : gguf, new TranslatedTensor(gguf, entry.getKey(), rows, cols,
                    storage, ggmlTypeOf(storage), rotary));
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
                    descriptor.type().name(), ExpressoTarget.ggmlType(descriptor.type().name()), false));
        }
        return new ModelTranslation(origin, false, gguf.metadata(), tensors);
    }

    private static String storage(DType type) {
        return "NNJava " + type.name();
    }

    private static int ggmlTypeOf(String storage) {
        return switch (storage) {
            case "NNJava FP32" -> ExpressoTarget.GGML_F32;
            case "NNJava FP16" -> 1;
            case "NNJava BF16" -> 30;
            default -> -1;
        };
    }
}
