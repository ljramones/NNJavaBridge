package org.dynamisengine.nn.bridge;

/**
 * One tensor expressed in the engine's GGUF naming.
 *
 * @param name GGUF tensor name
 * @param source name in the originating representation (NNJava parameter or GGUF tensor)
 * @param rows output features, or 1 for a vector
 * @param cols input features, or the vector length
 * @param storage storage as the source holds it, for example {@code NNJava FP32} or {@code Q4_K}
 * @param ggmlType GGML type that holds the values without conversion, or -1 if GGUF has none
 * @param interleaveRotaryRows true if rows must be reordered from NNJava's split-half rotary layout to GGUF's
 *                             interleaved layout; whole rows move, so the reordering is exact
 * @param exportable true if the source holds the bytes the bridge would write (FP32 values, or frozen GGML blocks
 *                   retained at import)
 */
public record TranslatedTensor(String name, String source, long rows, long cols, String storage, int ggmlType,
                               boolean interleaveRotaryRows, boolean exportable) {
}
