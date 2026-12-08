package org.dynamisengine.nn.bridge;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

/**
 * The engine's qualified checkpoint, read through NNJava's container reader, must satisfy every requirement the
 * bridge holds for the engine. NNJava's own model loader must reject it, which is the loader gap the bridge reports.
 */
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class CheckpointBridgeTest {
    @Test
    void engineCheckpointMatchesTheTargetAndNNJavaReportsItsLoaderGap() throws Exception {
        var report = NNJavaBridge.checkCheckpoint(Path.of(System.getProperty("nnjava.test.gguf")));
        List<Finding> findings = report.findings();
        assertEquals(1, findings.size(), report.describe());
        var loader = findings.getFirst();
        assertEquals(Finding.Category.NNJAVA_LOADER, loader.category());
        assertTrue(loader.found().contains("tensor count"), loader.found());
        assertTrue(report.describe().contains(": matches the ExpressoInference 0.1.0 mapping, but NNJava cannot load it"), report.describe());
        System.out.println(report.describe());
    }
}
