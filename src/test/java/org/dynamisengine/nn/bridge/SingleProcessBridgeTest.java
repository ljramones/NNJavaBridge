package org.dynamisengine.nn.bridge;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ServiceLoader;

import org.dynamisengine.nn.backend.BackendProvider;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.pretrained.WeightLoadLimits;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.condition.EnabledOnOs;
import org.junit.jupiter.api.condition.OS;

/**
 * The whole bridge in one JVM: NNJava loads Llama 3.1 8B on its GPU backend with the original Q4_K/Q6_K blocks retained,
 * runs its own forward pass, and {@link BridgedModel#open} hands the model to the engine. NNJava and the engine share
 * DynamisGPU and DynamisMLKernels, so the engine's logits and tokens must equal a direct load of the file byte for byte.
 */
@EnabledOnOs(OS.MAC)
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class SingleProcessBridgeTest {
    private static final String PROMPT = "The largest planet in our solar system is";
    private static final int JUPITER = 50789;

    @Test
    void nnjavaGpuModelRunsInTheEngineInTheSameProcess() throws Exception {
        Path original = Path.of(System.getProperty("nnjava.test.gguf"));
        int[] prompt;
        float[] expected;
        int[] expectedTokens;
        try (var model = LlamaModel.open(original, 256); var session = model.session()) {
            prompt = model.tokenizer().encode(PROMPT, true, false);
            expected = session.prefill(prompt);
            session.truncate(0);
            expectedTokens = session.generate(prompt, 8, 0, 117);
        }

        var checkpoint = GgufLlamaCheckpoint.open(original);
        var config = checkpoint.configuration();
        var provider = ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get)
                .filter(p -> p.id().equals("dynamis-gpu-throughput")).findFirst().orElseThrow();
        Path exported;
        try (var context = ExecutionContext.open(provider.id(), provider.devices().getFirst().id());
             var nnjava = checkpoint.load(context, 256, new WeightLoadLimits(Long.MAX_VALUE, Integer.MAX_VALUE), true)) {
            try (var ids = context.tensor(prompt, Shape.of(1, prompt.length)); var logits = nnjava.forward(ids)) {
                float[] all = logits.toFloatArray();
                int offset = (prompt.length - 1) * config.vocabularySize(), best = 0;
                for (int i = 1; i < config.vocabularySize(); i++) {
                    if (all[offset + i] > all[offset + best]) best = i;
                }
                assertEquals(JUPITER, best, "NNJava's own forward pass on the GPU");
            }
            try (var bridged = BridgedModel.open("Llama 3.1 8B Instruct via NNJava", nnjava, config,
                    checkpoint.tokenizerMetadata(), 256); var session = bridged.model().session()) {
                exported = bridged.file();
                assertTrue(Files.isRegularFile(exported));
                float[] actual = session.prefill(prompt);
                session.truncate(0);
                int[] tokens = session.generate(prompt, 8, 0, 117);
                assertArrayEquals(expected, actual, "prefill logits must be byte-identical to the original file");
                assertArrayEquals(expectedTokens, tokens);
                assertEquals(JUPITER, tokens[0]);
            }
        }
        assertFalse(Files.exists(exported), "closing the bridged model deletes its GGUF");
    }
}
