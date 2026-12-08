# NNJavaBridge

NNJavaBridge is the optional adapter between the [NNJava](https://github.com/ljramones/NNJava) framework and the [ExpressoInference](https://github.com/ljramones/ExpressoInference) engine. It translates an NNJava Llama model's configuration, parameter names and tokenizer information into the engine's GGUF mapping and checks the result against the one representation the engine opens. Neither product depends on the bridge.

**Status.** With NNJava 0.1.0 and ExpressoInference 0.1.0 no NNJava-held model can be represented in the engine. The engine opens only the Llama 3.1 8B Instruct Q4_K_M GGUF mapping from a file. NNJava has no Q4_K or Q6_K encoder, no Llama 3.1 rotary frequency factors and no GGUF writer. `NNJavaBridge.open` therefore throws `UnsupportedModelException`, whose message lists every difference by category. [docs/bridge-gap.md](docs/bridge-gap.md) records the missing representations and the smallest extensions that would close the gap.

## Coordinates

| Artifact | Coordinate |
|---|---|
| Bridge | `org.dynamisengine:nnjava-bridge:0.1.0-SNAPSHOT` |
| JPMS module | `org.dynamisengine.nn.bridge` |
| Java package | `org.dynamisengine.nn.bridge` |

The bridge brings in `org.dynamisengine:nnjava-pretrained` and `nnjava-formats` 0.1.0-SNAPSHOT, and `org.dynamisengine:expresso-inference` 0.1.0-SNAPSHOT with its runtime. A consumer adds an NNJava execution backend such as `nnjava-backend-vectrix` (or the `neuralnetworks` aggregate) to build models. NNJava's Vectrix 5 preview and the engine's `vectrix-ml` 4.1.0 share the classpath; see the classpath note in the gap document.

## Use

```java
var config = new LlamaConfig(128_256, 4096, 32, 131_072, 32, 8, 14_336, 1e-5f, 500_000,
        false, 128_000, List.of(128_001, 128_008, 128_009));
CompatibilityReport report = NNJavaBridge.check("my-model", config);
System.out.println(report.describe());           // grouped differences
report.missingRepresentations();                 // what would have to exist

try (var context = ExecutionContext.cpu(); var model = config.definition(4096).build(context)) {
    NNJavaBridge.open("my-model", model, config, 4096);   // throws UnsupportedModelException today
}
```

`NNJavaBridge.checkCheckpoint(path)` reads a GGUF checkpoint's metadata and tensor descriptors through NNJava's reader, checks them against the engine mapping and records whether NNJava's own loader accepts the file.

## Build

The bridge builds against NNJava and ExpressoInference artifacts. Until they are published, install both from checkouts with their verified released dependencies, as CI does:

```sh
MAVEN_REPOSITORY=~/.m2/repository .github/scripts/install-upstream.sh ../NNJava ../ExpressoInference
mvn clean verify
mvn -Dnnjava.test.gguf=/absolute/path/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf verify
```

The last command also runs `CheckpointBridgeTest` against the engine's qualified checkpoint. CI runs it on the self-hosted M4 Max runner, using the repository variable `BRIDGE_GGUF`.
