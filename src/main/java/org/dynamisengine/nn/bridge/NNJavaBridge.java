package org.dynamisengine.nn.bridge;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Map;

import org.dynamisengine.nn.formats.Gguf;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.pretrained.LlamaConfig;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

/**
 * Entry point for using NNJava Llama models with ExpressoInference.
 *
 * <p>The bridge translates an NNJava model's configuration, parameter names and tokenizer data into the engine's GGUF
 * mapping, checks the result against {@link ExpressoTarget}, and writes it as a GGUF that the engine opens. Today the
 * representable model is Llama 3.1 8B Instruct Q4_K_M loaded through {@code GgufLlamaCheckpoint} with
 * {@code retainEncodedBlocks}: its rotary factors, Q4_K/Q6_K blocks and tokenizer translate without loss, so the engine
 * produces the same logits as from the original file.
 *
 * <p>This class needs only NNJava. {@link BridgedModel#open} also needs ExpressoInference (an optional dependency) in
 * the same process.
 */
public final class NNJavaBridge {
    private NNJavaBridge() {
    }

    /** Checks a built NNJava model with its configuration; tokenizer data is reported as missing. */
    public static CompatibilityReport check(String name, CausalLanguageModel model, LlamaConfig config) {
        return check(name, model, config, Map.of());
    }

    /** Checks a built NNJava model with its configuration and {@code tokenizer.*} metadata. */
    public static CompatibilityReport check(String name, CausalLanguageModel model, LlamaConfig config, Map<String, Object> tokenizer) {
        return CompatibilityReport.check(translate(name, model, config, tokenizer));
    }

    /** Checks the parameters NNJava would allocate for a configuration, without allocating them. */
    public static CompatibilityReport check(String name, LlamaConfig config) {
        return CompatibilityReport.check(NNJavaTranslator.translate("NNJava configuration '" + name + "'", config,
                NNJavaTranslator.declaredParameters(config)));
    }

    /**
     * Checks a GGUF checkpoint as NNJava reads it, and records whether NNJava's own loader accepts it.
     * Reads container metadata and tensor descriptors only.
     */
    public static CompatibilityReport checkCheckpoint(Path gguf) throws IOException {
        CompatibilityReport report;
        try (var file = Gguf.open(gguf)) {
            report = CompatibilityReport.check(NNJavaTranslator.translate("GGUF " + gguf.getFileName(), file));
        }
        var findings = new ArrayList<>(report.findings());
        try {
            GgufLlamaCheckpoint.open(gguf);
        } catch (IOException rejected) {
            String reason = rejected.getMessage() + (rejected.getCause() == null ? "" : ": " + rejected.getCause().getMessage());
            findings.add(new Finding(Finding.Category.NNJAVA_LOADER, "GgufLlamaCheckpoint.open", reason,
                    "a Llama GGUF NNJava can load"));
        }
        return new CompatibilityReport(report.origin(), findings);
    }

    /**
     * Writes the model as the engine's GGUF mapping to {@code target}. Throws {@link UnsupportedModelException}, listing
     * every difference, if the model is not representable.
     */
    public static void export(String name, CausalLanguageModel model, LlamaConfig config, Map<String, Object> tokenizer, Path target)
            throws IOException {
        var translation = translate(name, model, config, tokenizer);
        var report = CompatibilityReport.check(translation);
        if (!report.supported()) {
            throw new UnsupportedModelException(report);
        }
        LlamaExport.write(target, name, config, translation, LlamaExport.of(model));
    }

    static ModelTranslation translate(String name, CausalLanguageModel model, LlamaConfig config, Map<String, Object> tokenizer) {
        return NNJavaTranslator.translate("NNJava model '" + name + "'", config, NNJavaTranslator.parameters(model), tokenizer);
    }
}
