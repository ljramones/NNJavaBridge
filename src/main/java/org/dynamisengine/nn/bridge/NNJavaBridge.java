package org.dynamisengine.nn.bridge;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;

import org.dynamisengine.nn.formats.Gguf;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.pretrained.LlamaConfig;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

/**
 * Entry point for using NNJava models with ExpressoInference.
 *
 * <p>The bridge translates an NNJava Llama model's configuration, parameter names and tokenizer information into the
 * engine's GGUF mapping and checks the result against {@link ExpressoTarget}. With NNJava 0.1.0 and ExpressoInference
 * 0.1.0 no NNJava-held model can be represented: the engine opens only the Llama 3.1 8B Instruct Q4_K_M GGUF mapping
 * from a file, while NNJava has no Q4_K/Q6_K encoder, no Llama 3.1 rotary frequency factors and no GGUF writer.
 * {@link #open} therefore reports every difference instead of returning a model. See {@code docs/bridge-gap.md}.
 */
public final class NNJavaBridge {
    private NNJavaBridge() {
    }

    /** Checks a built NNJava model with its configuration. */
    public static CompatibilityReport check(String name, CausalLanguageModel model, LlamaConfig config) {
        return CompatibilityReport.check(NNJavaTranslator.translate("NNJava model '" + name + "'", config,
                NNJavaTranslator.parameters(model)));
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
                    "a Llama GGUF with Q4_0, F16 or F32 matrices and no rotary frequency factors"));
        }
        return new CompatibilityReport(report.origin(), findings);
    }

    /**
     * Opens an NNJava model on the engine once a transfer path exists. With the current products this always throws
     * {@link UnsupportedModelException}, whose message lists every difference by category.
     */
    public static LlamaModel open(String name, CausalLanguageModel model, LlamaConfig config, int capacity) {
        if (capacity < 1 || capacity > ExpressoTarget.MAX_CONTEXT) {
            throw new IllegalArgumentException("Context capacity is outside the engine's range");
        }
        throw new UnsupportedModelException(check(name, model, config));
    }
}
