package org.dynamisengine.nn.bridge;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * The single model representation that ExpressoInference 0.1.0 opens: the Llama 3.1 8B Instruct Q4_K_M GGUF mapping.
 *
 * <p>The values mirror {@code LlamaModel.validate} in expresso-inference 0.1.0-SNAPSHOT (ExpressoInference commit
 * 92de01e, unchanged from NNJava b1a4c5c). The engine performs the authoritative check when it opens a file; this
 * description lets the bridge explain, before any file exists, which parts of an NNJava model cannot be represented.
 */
public final class ExpressoTarget {
    public static final String ARCHITECTURE = "llama";
    public static final int VOCABULARY = 128_256;
    public static final int WIDTH = 4096;
    public static final int BLOCKS = 32;
    public static final int HIDDEN = 14_336;
    public static final int QUERY_HEADS = 32;
    public static final int KEY_VALUE_HEADS = 8;
    public static final int HEAD_DIMENSION = 128;
    public static final int ROPE_FREQUENCY_FACTORS = 64;
    public static final double ROPE_BASE = 500_000.0;
    public static final int TENSOR_COUNT = 292;
    public static final int MAX_CONTEXT = 131_072;
    /** GGUF {@code general.file_type} 15 is "mostly Q4_K_M". */
    public static final int FILE_TYPE = 15;
    public static final int BOS_TOKEN = 128_000;
    public static final int EOS_TOKEN = 128_009;
    /** Token IDs the engine treats as end of generation ({@code LlamaModel.isEndOfGeneration}). */
    public static final Set<Integer> END_OF_GENERATION = Set.of(128_001, 128_008, 128_009);
    public static final String TOKENIZER_MODEL = "gpt2";
    public static final String TOKENIZER_PRE = "llama-bpe";

    /** GGUF {@code general.quantization_version} of the K-quant blocks. */
    public static final int QUANTIZATION_VERSION = 2;
    public static final int GGML_F32 = 0;
    public static final int GGML_Q4_K = 12;
    public static final int GGML_Q6_K = 14;

    private static final Map<String, TensorRequirement> TENSORS = build();

    private ExpressoTarget() {
    }

    /** Required tensors by GGUF name, in file order of the reference checkpoint's logical layout. */
    public static Map<String, TensorRequirement> tensors() {
        return TENSORS;
    }

    private static Map<String, TensorRequirement> build() {
        var map = new LinkedHashMap<String, TensorRequirement>();
        put(map, "token_embd.weight", VOCABULARY, WIDTH, GGML_Q4_K);
        put(map, "output.weight", VOCABULARY, WIDTH, GGML_Q6_K);
        put(map, "output_norm.weight", 1, WIDTH, GGML_F32);
        put(map, "rope_freqs.weight", 1, ROPE_FREQUENCY_FACTORS, GGML_F32);
        int kv = KEY_VALUE_HEADS * HEAD_DIMENSION;
        for (int i = 0; i < BLOCKS; i++) {
            String b = "blk." + i + ".";
            put(map, b + "attn_norm.weight", 1, WIDTH, GGML_F32);
            put(map, b + "ffn_norm.weight", 1, WIDTH, GGML_F32);
            put(map, b + "attn_q.weight", WIDTH, WIDTH, GGML_Q4_K);
            put(map, b + "attn_k.weight", kv, WIDTH, GGML_Q4_K);
            put(map, b + "attn_v.weight", kv, WIDTH, GGML_Q4_K, GGML_Q6_K);
            put(map, b + "attn_output.weight", WIDTH, WIDTH, GGML_Q4_K);
            put(map, b + "ffn_up.weight", HIDDEN, WIDTH, GGML_Q4_K);
            put(map, b + "ffn_gate.weight", HIDDEN, WIDTH, GGML_Q4_K);
            put(map, b + "ffn_down.weight", WIDTH, HIDDEN, GGML_Q4_K, GGML_Q6_K);
        }
        if (map.size() != TENSOR_COUNT) {
            throw new IllegalStateException("Target tensor table has " + map.size() + " entries");
        }
        return Collections.unmodifiableMap(map);
    }

    private static void put(Map<String, TensorRequirement> map, String name, long rows, long cols, Integer... types) {
        map.put(name, new TensorRequirement(name, rows, cols, Set.of(types)));
    }

    /** GGML type ID for a storage name reported by NNJava's GGUF reader, or -1 if GGUF has no such type. */
    static int ggmlType(String storage) {
        return switch (storage) {
            case "F32" -> 0;
            case "F16" -> 1;
            case "Q4_0" -> 2;
            case "Q4_1" -> 3;
            case "Q5_0" -> 6;
            case "Q5_1" -> 7;
            case "Q8_0" -> 8;
            case "Q2_K" -> 10;
            case "Q3_K" -> 11;
            case "Q4_K" -> 12;
            case "Q5_K" -> 13;
            case "Q6_K" -> 14;
            case "Q8_K" -> 15;
            case "BF16" -> 30;
            default -> -1;
        };
    }

    static String ggmlName(int type) {
        return switch (type) {
            case 0 -> "F32";
            case 1 -> "F16";
            case 2 -> "Q4_0";
            case 12 -> "Q4_K";
            case 14 -> "Q6_K";
            default -> "GGML type " + type;
        };
    }
}
