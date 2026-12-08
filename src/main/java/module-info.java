/** Optional adapter from NNJava-built models to the ExpressoInference engine. Neither product depends on it. */
module org.dynamisengine.nn.bridge {
    requires transitive org.dynamisengine.nn.pretrained;
    requires transitive org.dynamisengine.nn.formats;
    requires static transitive org.dynamisengine.expresso.inference; // optional: only BridgedModel opens the engine
    exports org.dynamisengine.nn.bridge;
}
