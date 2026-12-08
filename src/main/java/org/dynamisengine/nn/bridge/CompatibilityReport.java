package org.dynamisengine.nn.bridge;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.LongPredicate;

/** Result of checking a translated model against {@link ExpressoTarget}. */
public record CompatibilityReport(String origin, List<Finding> findings) {
    public CompatibilityReport {
        findings = List.copyOf(findings);
    }

    /** Checks a translation against the single representation the engine opens. */
    public static CompatibilityReport check(ModelTranslation model) {
        var findings = new ArrayList<Finding>();
        var m = model.metadata();
        text(findings, m, "general.architecture", ExpressoTarget.ARCHITECTURE, Finding.Category.ARCHITECTURE);
        number(findings, m, "llama.block_count", ExpressoTarget.BLOCKS);
        number(findings, m, "llama.embedding_length", ExpressoTarget.WIDTH);
        number(findings, m, "llama.feed_forward_length", ExpressoTarget.HIDDEN);
        number(findings, m, "llama.attention.head_count", ExpressoTarget.QUERY_HEADS);
        number(findings, m, "llama.attention.head_count_kv", ExpressoTarget.KEY_VALUE_HEADS);
        number(findings, m, "llama.rope.dimension_count", ExpressoTarget.HEAD_DIMENSION);
        number(findings, m, "llama.vocab_size", ExpressoTarget.VOCABULARY);
        if (!(m.get("llama.rope.freq_base") instanceof Number base) || base.doubleValue() != ExpressoTarget.ROPE_BASE) {
            findings.add(new Finding(Finding.Category.ARCHITECTURE, "llama.rope.freq_base", String.valueOf(m.get("llama.rope.freq_base")),
                    String.valueOf(ExpressoTarget.ROPE_BASE)));
        }
        if (!(m.get("llama.context_length") instanceof Number context) || context.longValue() < 1) {
            findings.add(new Finding(Finding.Category.ARCHITECTURE, "llama.context_length", String.valueOf(m.get("llama.context_length")),
                    "positive; a session capacity of at most " + ExpressoTarget.MAX_CONTEXT));
        }
        if (!model.fromNNJavaModel()) {
            require(findings, m, "general.file_type", v -> v == ExpressoTarget.FILE_TYPE, "15 (mostly Q4_K_M)", Finding.Category.WEIGHT_ENCODING);
        }
        tokenizer(findings, model);
        tensors(findings, model);
        return new CompatibilityReport(model.origin(), findings);
    }

    /** True only if no difference was found. */
    public boolean supported() {
        return findings.isEmpty();
    }

    /** Findings grouped by category, in category order. */
    public Map<Finding.Category, List<Finding>> byCategory() {
        var groups = new EnumMap<Finding.Category, List<Finding>>(Finding.Category.class);
        for (var finding : findings) {
            groups.computeIfAbsent(finding.category(), k -> new ArrayList<>()).add(finding);
        }
        return groups;
    }

    /** The representations or capabilities that would have to exist for this model to run on the engine. */
    public List<String> missingRepresentations() {
        return byCategory().keySet().stream().map(Finding.Category::missing).toList();
    }

    /** A multi-line diagnostic suitable for an exception message or a log. */
    public String describe() {
        if (supported()) {
            return origin + ": compatible with ExpressoInference 0.1.0";
        }
        boolean engineMapping = findings.stream().allMatch(f -> f.category() == Finding.Category.NNJAVA_LOADER);
        var text = new StringBuilder(origin).append(engineMapping
                ? ": matches the ExpressoInference 0.1.0 mapping, but NNJava cannot load it as a model ("
                : ": not representable in ExpressoInference 0.1.0, which opens only the Llama 3.1 8B Instruct Q4_K_M GGUF mapping (")
                .append(findings.size()).append(findings.size() == 1 ? " finding)\n" : " findings)\n");
        for (var group : byCategory().entrySet()) {
            text.append("  ").append(group.getKey()).append(" (").append(group.getValue().size()).append("): ")
                    .append(group.getKey().missing()).append('\n');
            var summary = new LinkedHashMap<String, List<String>>();
            for (var f : group.getValue()) {
                summary.computeIfAbsent("found " + f.found() + ", required " + f.required(), k -> new ArrayList<>()).add(f.subject());
            }
            int shown = 0;
            for (var line : summary.entrySet()) {
                if (shown++ == 6) {
                    text.append("    ... ").append(summary.size() - 6).append(" further kinds\n");
                    break;
                }
                var subjects = line.getValue();
                text.append("    ").append(subjects.getFirst());
                if (subjects.size() > 1) {
                    text.append(" and ").append(subjects.size() - 1).append(" more");
                }
                text.append(": ").append(line.getKey()).append('\n');
            }
        }
        return text.toString();
    }

    private static void tokenizer(List<Finding> findings, ModelTranslation model) {
        var m = model.metadata();
        require(findings, m, "tokenizer.ggml.bos_token_id", v -> v == ExpressoTarget.BOS_TOKEN, String.valueOf(ExpressoTarget.BOS_TOKEN),
                Finding.Category.TOKENIZER);
        if (model.fromNNJavaModel()) {
            // NNJava carries end tokens in its configuration; the engine decides end-of-generation itself.
            var eos = m.get("nnjava.eos_token_ids") instanceof List<?> list ? list : List.of();
            if (!eos.contains(ExpressoTarget.EOS_TOKEN)) {
                findings.add(new Finding(Finding.Category.TOKENIZER, "eos_token_ids", String.valueOf(eos), "contains " + ExpressoTarget.EOS_TOKEN));
            }
            for (Object id : eos) {
                if (id instanceof Integer token && !ExpressoTarget.END_OF_GENERATION.contains(token)) {
                    findings.add(new Finding(Finding.Category.TOKENIZER, "eos_token_ids", String.valueOf(token),
                            "an engine end-of-generation ID " + ExpressoTarget.END_OF_GENERATION));
                }
            }
            if (!m.containsKey("tokenizer.ggml.tokens")) {
                for (String key : List.of("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.merges",
                        "tokenizer.ggml.token_type")) {
                    findings.add(new Finding(Finding.Category.TOKENIZER, key, "absent from NNJava LlamaConfig", "checkpoint tokenizer data"));
                }
                return;
            }
        }
        {
            require(findings, m, "tokenizer.ggml.eos_token_id", v -> v == ExpressoTarget.EOS_TOKEN, String.valueOf(ExpressoTarget.EOS_TOKEN),
                    Finding.Category.TOKENIZER);
            if (m.get("tokenizer.ggml.eos_token_id") instanceof Number eos && !ExpressoTarget.END_OF_GENERATION.contains(eos.intValue())) {
                findings.add(new Finding(Finding.Category.TOKENIZER, "tokenizer.ggml.eos_token_id", eos.toString(), "an engine end-of-generation ID"));
            }
            text(findings, m, "tokenizer.ggml.model", ExpressoTarget.TOKENIZER_MODEL, Finding.Category.TOKENIZER);
            text(findings, m, "tokenizer.ggml.pre", ExpressoTarget.TOKENIZER_PRE, Finding.Category.TOKENIZER);
            for (String key : List.of("tokenizer.ggml.tokens", "tokenizer.ggml.token_type")) {
                if (!(m.get(key) instanceof List<?> list) || list.size() != ExpressoTarget.VOCABULARY) {
                    findings.add(new Finding(Finding.Category.TOKENIZER, key, m.get(key) instanceof List<?> list ? list.size() + " entries" : "absent",
                            ExpressoTarget.VOCABULARY + " entries"));
                }
            }
            if (!(m.get("tokenizer.ggml.merges") instanceof List<?> merges) || merges.isEmpty()) {
                findings.add(new Finding(Finding.Category.TOKENIZER, "tokenizer.ggml.merges", "absent", "byte-pair merges"));
            }
        }
    }

    private static void tensors(List<Finding> findings, ModelTranslation model) {
        var present = model.tensors();
        for (var required : ExpressoTarget.tensors().values()) {
            var tensor = present.get(required.name());
            var category = required.name().equals("rope_freqs.weight") ? Finding.Category.ROPE_FACTORS : Finding.Category.TENSOR_LAYOUT;
            if (tensor == null) {
                findings.add(new Finding(category, required.name(), "absent", shape(required.rows(), required.cols()) + " " + types(required.ggmlTypes())));
                continue;
            }
            if (tensor.rows() != required.rows() || tensor.cols() != required.cols()) {
                findings.add(new Finding(Finding.Category.ARCHITECTURE, required.name(), shape(tensor.rows(), tensor.cols()),
                        shape(required.rows(), required.cols())));
            }
            if (!required.ggmlTypes().contains(tensor.ggmlType())) {
                String found = tensor.ggmlType() < 0 ? tensor.storage() : ExpressoTarget.ggmlName(tensor.ggmlType())
                        + (tensor.storage().startsWith("NNJava") ? " (" + tensor.storage() + ")" : "");
                findings.add(new Finding(Finding.Category.WEIGHT_ENCODING, required.name(), found, types(required.ggmlTypes())));
            } else if (!tensor.exportable()) {
                findings.add(new Finding(Finding.Category.WEIGHT_TRANSFER, required.name(), tensor.storage() + " without its original blocks",
                        "blocks retained at import (GgufLlamaCheckpoint.load(..., retainEncodedBlocks = true))"));
            }
        }
        for (var tensor : present.entrySet()) {
            if (!ExpressoTarget.tensors().containsKey(tensor.getKey())) {
                findings.add(new Finding(Finding.Category.TENSOR_LAYOUT, tensor.getValue().source(), "unexpected tensor",
                        "only the " + ExpressoTarget.TENSOR_COUNT + " tensors of the engine's mapping"));
            }
        }
    }

    private static String shape(long rows, long cols) {
        return rows == 1 ? "[" + cols + "]" : "[" + rows + " x " + cols + "]";
    }

    private static String types(Set<Integer> types) {
        return String.join(" or ", types.stream().sorted().map(ExpressoTarget::ggmlName).toList());
    }

    private static void number(List<Finding> findings, Map<String, Object> m, String key, long expected) {
        require(findings, m, key, v -> v == expected, String.valueOf(expected), Finding.Category.ARCHITECTURE);
    }

    private static void require(List<Finding> findings, Map<String, Object> m, String key, LongPredicate ok, String expected,
                                Finding.Category category) {
        Object value = m.get(key);
        if (!(value instanceof Number n) || !ok.test(n.longValue())) {
            findings.add(new Finding(category, key, value == null ? "absent" : value.toString(), expected));
        }
    }

    private static void text(List<Finding> findings, Map<String, Object> m, String key, String expected, Finding.Category category) {
        if (!Objects.equals(m.get(key), expected)) {
            findings.add(new Finding(category, key, String.valueOf(m.get(key)), expected));
        }
    }
}
