package org.dynamisengine.nn.bridge;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A model described in the engine's GGUF vocabulary: metadata keys and tensors by GGUF name.
 *
 * @param origin human-readable source, used in diagnostics
 * @param fromNNJavaModel true for an in-memory NNJava model, false for a GGUF file read through NNJava
 */
public record ModelTranslation(String origin, boolean fromNNJavaModel, Map<String, Object> metadata,
                               Map<String, TranslatedTensor> tensors) {
    public ModelTranslation {
        metadata = Collections.unmodifiableMap(new LinkedHashMap<>(metadata));
        tensors = Collections.unmodifiableMap(new LinkedHashMap<>(tensors));
    }
}
