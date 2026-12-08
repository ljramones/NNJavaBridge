package org.dynamisengine.nn.bridge;

/** Thrown when a model cannot be represented in the engine; the message lists every difference by category. */
public final class UnsupportedModelException extends IllegalArgumentException {
    private final transient CompatibilityReport report;

    public UnsupportedModelException(CompatibilityReport report) {
        super(report.describe());
        this.report = report;
    }

    public CompatibilityReport report() {
        return report;
    }
}
