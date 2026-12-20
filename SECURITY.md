# Security scope

AirLLM GGUF is a local inference prototype. Treat both model files and their directories as trusted inputs. Keep files unchanged while they are memory-mapped. Malformed or oversized input, long contexts and large images can still exhaust resources. Run unfamiliar models in an isolated environment if you need an additional trust boundary.

The package supports local GGUF files with bounded metadata reads and validated tensor bounds. It uses the built-in PyTorch and Transformers implementations and a fixed chat template. The release excludes executable checkpoint deserialisation, remote model-code loading, upstream training and publishing scripts, datasets and model weights.

Use the [hash-locked installation instructions](README.md#quick-start) for the audited dependencies. The [dependency audit](DEPENDENCY-AUDIT.md) documents the package sources, known advisories and limits of the checks.

Please use the repository's private vulnerability reporting feature if available. Avoid putting secrets or exploit details in a public issue.
