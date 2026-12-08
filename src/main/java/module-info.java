/** Optional adapter from NNJava-built models to the ExpressoInference engine. Neither product depends on it. */
module org.dynamisengine.nn.bridge {
    requires transitive org.dynamisengine.nn.pretrained;
    requires transitive org.dynamisengine.nn.formats;
    requires transitive org.dynamisengine.expresso.inference;
    exports org.dynamisengine.nn.bridge;
}
