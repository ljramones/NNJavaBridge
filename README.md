# NNJavaBridge

NNJavaBridge is the optional adapter between the [NNJava](https://github.com/ljramones/NNJava) framework and the [ExpressoInference](https://github.com/ljramones/ExpressoInference) engine. It translates an NNJava Llama model's configuration, parameter names and tokenizer information into the engine's GGUF mapping and checks the result against the one representation the engine opens. Neither product depends on the bridge.

**Status.** Llama 3.1 8B Instruct Q4_K_M loaded through NNJava is supported and byte-exact. NNJava loads the checkpoint with `GgufLlamaCheckpoint.load(..., retainEncodedBlocks = true)`, keeping its rotary factors, original Q4_K/Q6_K blocks and tokenizer data. The bridge translates and writes them as the engine's GGUF mapping. The engine then produces byte-identical logits and tokens to a direct load of the original file. Other NNJava models get a categorized `UnsupportedModelException`; [docs/bridge-gap.md](docs/bridge-gap.md) lists what is still missing for them.

## Coordinates

| Artifact | Coordinate |
|---|---|
| Bridge | `org.dynamisengine:nnjava-bridge:0.1.0-SNAPSHOT` |
| JPMS module | `org.dynamisengine.nn.bridge` |
| Java package | `org.dynamisengine.nn.bridge` |

The bridge brings in `org.dynamisengine:nnjava-pretrained` and `nnjava-formats` 0.1.0-SNAPSHOT, and `org.dynamisengine:expresso-inference` 0.1.0-SNAPSHOT with its runtime. A consumer adds an NNJava execution backend such as `nnjava-backend-gpu` or `nnjava-backend-vectrix` (or the `neuralnetworks` aggregate) to build models. NNJava and the engine share one runtime: DynamisGPU 2.0.0, Vectrix 5.0.0 and DynamisMLKernels 0.1.0 (GitHub release bundles).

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

The bridge builds against NNJava and ExpressoInference artifacts. Until they are published, install both at their pinned commits with their verified released dependencies, as CI does:

```sh
MAVEN_REPOSITORY=~/.m2/repository .github/scripts/install-upstream.sh .ci/nnjava .ci/expresso
mvn clean verify
mvn -Dnnjava.test.gguf=/absolute/path/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf verify
```

The last command also runs `CheckpointBridgeTest` against the engine's qualified checkpoint. CI runs it on the self-hosted M4 Max runner, using the repository variable `BRIDGE_GGUF`.

### Upstream pins

[`.github/upstream-pins`](.github/upstream-pins) records the full commit SHA of NNJava (`NNJAVA`) and ExpressoInference (`EXPRESSO`) that the bridge builds against. `install-upstream.sh` clones a checkout directory that does not exist yet at its pin. It refuses any checkout, new or existing (such as `../NNJava`), that is not exactly the pinned commit or has local changes.

To bump a pin, replace the SHA with the full SHA of a commit on that repository's `main` (`git rev-parse origin/main` in a fetched checkout), delete `.ci/`, and run the commands above. Commit the pin change on its own, so CI proves the bridge against the new upstream.

After the NNJava and ExpressoInference 0.1.0 releases, the pins and the source builds will be replaced by the released Maven bundles, installed by SHA-256 like the runtime bundles, and the bridge will depend on version 0.1.0.
