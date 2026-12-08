package org.dynamisengine.nn.bridge;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.pretrained.LlamaConfig;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

/**
 * An NNJava model opened in ExpressoInference through a GGUF the bridge wrote. Closing it closes the engine model,
 * then deletes the file, which must stay unchanged while the model is open.
 */
public final class BridgedModel implements AutoCloseable {
    private final LlamaModel model;
    private final Path file;

    BridgedModel(LlamaModel model, Path file) {
        this.model = model;
        this.file = file;
    }

    /**
     * Exports an NNJava model to a temporary GGUF ({@link NNJavaBridge#export}) and opens it in ExpressoInference.
     * Requires the engine in this process. Throws {@link UnsupportedModelException} if the model is not representable.
     */
    public static BridgedModel open(String name, CausalLanguageModel model, LlamaConfig config, Map<String, Object> tokenizer,
                                    int capacity) throws IOException {
        if (capacity < 1 || capacity > ExpressoTarget.MAX_CONTEXT) {
            throw new IllegalArgumentException("Context capacity is outside the engine's range");
        }
        Path file = Files.createTempFile("nnjava-bridge-", ".gguf");
        try {
            NNJavaBridge.export(name, model, config, tokenizer, file);
            return new BridgedModel(LlamaModel.open(file, capacity), file);
        } catch (IOException | RuntimeException | Error failure) {
            Files.deleteIfExists(file);
            throw failure;
        }
    }

    /** The engine model; use it through ExpressoInference's public API. */
    public LlamaModel model() {
        return model;
    }

    /** The GGUF the bridge wrote. */
    public Path file() {
        return file;
    }

    @Override
    public void close() {
        try {
            model.close();
        } finally {
            try {
                Files.deleteIfExists(file);
            } catch (IOException failure) {
                throw new UncheckedIOException(failure);
            }
        }
    }
}
