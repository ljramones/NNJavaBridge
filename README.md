# NNJavaBridge

NNJavaBridge is the optional adapter between the [NNJava](https://github.com/ljramones/NNJava) framework and the [ExpressoInference](https://github.com/ljramones/ExpressoInference) engine. It translates an NNJava Llama model's configuration, parameter names and tokenizer information into the engine's GGUF mapping and checks the result against the one representation the engine opens. Neither product depends on the bridge.

**Status.** Llama 3.1 8B Instruct Q4_K_M loaded through NNJava is supported and byte-exact. NNJava loads the checkpoint with `GgufLlamaCheckpoint.load(..., retainEncodedBlocks = true)`, keeping its rotary factors, original Q4_K/Q6_K blocks and tokenizer data. The bridge translates and writes them as the engine's GGUF mapping. The engine then produces byte-identical logits and tokens to a direct load of the original file. Other NNJava models get a categorized `UnsupportedModelException`; [docs/bridge-gap.md](docs/bridge-gap.md) lists what is still missing for them.

## Coordinates

| Artifact | Coordinate |
|---|---|
| Bridge | `org.dynamisengine:nnjava-bridge:0.1.0` (GitHub release [`v0.1.0`](https://github.com/ljramones/NNJavaBridge/releases/tag/v0.1.0); [release notes](docs/release-notes-0.1.0.md)) |
| JPMS module | `org.dynamisengine.nn.bridge` |
| Java package | `org.dynamisengine.nn.bridge` |

The bridge brings in `org.dynamisengine:nnjava-pretrained` and `nnjava-formats` 0.1.0, and `org.dynamisengine:expresso-inference` 0.1.0 with its runtime. A consumer adds an NNJava execution backend such as `nnjava-backend-gpu` or `nnjava-backend-vectrix` (or the `neuralnetworks` aggregate) to build models. NNJava and the engine share one runtime: DynamisGPU 2.0.0, Vectrix 5.0.0 and DynamisMLKernels (GitHub release bundles). NNJava 0.1.0 was built on DynamisMLKernels 0.1.0 and ExpressoInference 0.1.0 on 0.1.1. One process loads one, so the bridge's POM manages both kernel artifacts to 0.1.1, which only extends a decode route that is byte-equal to the generic kernel. Do the same in an application that uses both products.

## Use

```java
var checkpoint = GgufLlamaCheckpoint.open(gguf);
try (var context = ExecutionContext.open("dynamis-gpu-throughput", deviceId);
     var model = checkpoint.load(context, 4096, new WeightLoadLimits(Long.MAX_VALUE, Integer.MAX_VALUE), true)) {
    // ... use the model in NNJava ...
    NNJavaBridge.export("my model", model, checkpoint.configuration(), checkpoint.tokenizerMetadata(), target);
}
// In the engine, in this process or another one:
try (var engine = LlamaModel.open(target, 4096)) { ... }
```

`BridgedModel.open(name, model, config, tokenizer, capacity)` exports to a temporary file and opens it in the engine in one call. `NNJavaBridge.check(...)` and `checkCheckpoint(path)` report every difference without writing anything.

**One process.** NNJava's GPU backend and the engine run on the same DynamisGPU and kernel artifacts, so `BridgedModel.open` works in the process that built the model. `SingleProcessBridgeTest` checks this with Llama 3.1 8B: NNJava on its GPU backend, then the bridged engine, gives logits and tokens byte-identical to loading the original file. The bridge's dependency on ExpressoInference is optional, so an NNJava application can export without pulling in the engine's runtime.

## Build

The bridge builds against the NNJava and ExpressoInference 0.1.0 release bundles and their shared runtime. [`.github/scripts/install-bundles.sh`](.github/scripts/install-bundles.sh) downloads each one, verifies its SHA-256 and installs it, as CI does:

```sh
MAVEN_REPOSITORY=~/.m2/repository .github/scripts/install-bundles.sh
mvn clean verify
mvn -Dnnjava.test.gguf=/absolute/path/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf verify
```

The last command also runs `CheckpointBridgeTest` and `SingleProcessBridgeTest` against the engine's qualified checkpoint. CI runs them on the self-hosted M4 Max runner, using the repository variable `BRIDGE_GGUF`.

To move to newer NNJava or ExpressoInference releases, change their lines in `install-bundles.sh` (version and SHA-256) and the versions in `pom.xml` in one commit, so CI proves the bridge against them.

## Releasing

Releases are GitHub Maven bundles, like NNJava, ExpressoInference and the runtime. In the release commit, set the version in `pom.xml` (the script refuses a `-SNAPSHOT`) and `project.build.outputTimestamp` to the release date. Then build against the verified bundles in an isolated repository:

```sh
M2=$(mktemp -d)
MAVEN_REPOSITORY="$M2" .github/scripts/install-bundles.sh
scripts/package-release.sh -Dmaven.repo.local="$M2"
```

The script runs `mvn clean deploy` to a file repository in `target/release/repository`; further arguments go to Maven. It writes `target/release/nnjava-bridge-<version>-maven.zip`, which holds:
- that repository: the JAR, the sources JAR and the POM;
- `README.txt`, listing the bundles to install first and their SHA-256;
- `install.sh`.

`target/release/SHA256SUMS` lists the zip and the JAR. The build is reproducible, so run it twice in separate clones and compare `SHA256SUMS` before uploading.
