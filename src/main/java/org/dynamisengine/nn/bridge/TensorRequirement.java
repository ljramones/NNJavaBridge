package org.dynamisengine.nn.bridge;

import java.util.Set;

/** Shape and permitted GGML storage types of one tensor in the engine's GGUF mapping. Rows are output features. */
public record TensorRequirement(String name, long rows, long cols, Set<Integer> ggmlTypes) {
    public TensorRequirement {
        ggmlTypes = Set.copyOf(ggmlTypes);
    }
}
