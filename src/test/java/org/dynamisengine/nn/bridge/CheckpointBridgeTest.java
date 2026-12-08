package org.dynamisengine.nn.bridge;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

/**
 * The engine's qualified checkpoint, read through NNJava's container reader, satisfies every requirement the bridge
 * holds for the engine, and NNJava's own loader accepts it.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class CheckpointBridgeTest {
    @Test
    void engineCheckpointMatchesTheTargetAndNNJavaLoadsIt() throws Exception {
        var report = NNJavaBridge.checkCheckpoint(Path.of(System.getProperty("nnjava.test.gguf")));
        List<Finding> findings = report.findings();
        assertTrue(findings.isEmpty(), report.describe());
        assertTrue(report.supported());
    }
}
