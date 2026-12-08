package org.dynamisengine.nn.bridge;

/** One way in which a translated model differs from the representation the engine opens. */
public record Finding(Category category, String subject, String found, String required) {
    /** Kinds of difference, each tied to one missing representation or capability. */
    public enum Category {
        /** Geometry or model hyperparameters differ from the fixed Llama 3.1 8B graph. */
        ARCHITECTURE("The engine's Metal graph supports only the fixed Llama 3.1 8B geometry"),
        /** Llama 3.1 rotary frequency factors are absent. */
        ROPE_FACTORS("Llama 3.1 rotary frequency factors (rope_freqs.weight): NNJava's LlamaConfig and attention have no such parameter"),
        /** A tensor is stored in an encoding the engine does not read. */
        WEIGHT_ENCODING("GGML Q4_K / Q6_K block encoding of the weights: NNJava stores Q4_0 or floating point and has no Q4_K or Q6_K encoder"),
        /** A required tensor is missing, unexpected or misshapen. */
        TENSOR_LAYOUT("The engine's 292-tensor layout (separate Q6_K output head, all named tensors present)"),
        /** Tokenizer metadata or special tokens differ. */
        TOKENIZER("GGUF tokenizer metadata (gpt2 / llama-bpe vocabulary, merges, token types, BOS 128000, EOS 128009)"),
        /** The engine has no way to receive the weights. */
        WEIGHT_TRANSFER("A transfer path for NNJava-held weights: the engine opens weights only from a GGUF file and NNJava has no GGUF writer"),
        /** NNJava itself cannot load the source checkpoint. */
        NNJAVA_LOADER("NNJava's GgufLlamaCheckpoint cannot load this checkpoint");

        private final String missing;

        Category(String missing) {
            this.missing = missing;
        }

        /** The representation or capability whose absence this category records. */
        public String missing() {
            return missing;
        }
    }
}
