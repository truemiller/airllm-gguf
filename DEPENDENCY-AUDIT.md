# Dependency audit

**2026-12-20.** Scope covers the Python runtime, text and vision extras, build dependency, and transitive packages in the [CPU lock](environments/cpu/uv.lock) and [CUDA 13.0 lock](environments/cuda/uv.lock). The CPU profile also covers its vision extra.

## Findings and changes

| Development version observed | Finding | Pinned replacement |
| --- | --- | --- |
| Accelerate 1.13.0 | Sharded checkpoint loading can access files outside the intended model directory or block on special files. The GGUF loader uses Accelerate's tensor placement helpers. The affected sharded checkpoint loading APIs are outside that path. [Accelerate advisory](https://osv.dev/vulnerability/GHSA-4j2p-28q2-5m79) | 1.16.0 |
| PyTorch 2.11.0+cu128 | Memory corruption in `torch.jit.script`. The GGUF loader uses eager inference. [PyTorch advisory](https://osv.dev/vulnerability/GHSA-rrmf-rvhw-rf47) | 2.14.1, paired with torchvision 0.29.1 |
| setuptools 78.1.0 | Published advisories cover legacy package-index file writes, legacy namespace installation and source distribution exclusions. [Package index](https://osv.dev/vulnerability/GHSA-5rjg-fvgr-3xxf) / [Namespace installation](https://osv.dev/vulnerability/GHSA-xmj3-9gf7-h52w) / [Source distributions](https://osv.dev/vulnerability/PYSEC-2026-3447) | 84.2.1 |

These are advisories for versions observed in the development environment. They are not evidence of a compromise in this repository.

## Supply-chain checks

- **Advisories.** OSV returned zero matches for the 71 distinct locked name/version pairs, including CPU, CUDA and build dependencies across the two profiles. The scan included malicious-package records and checked the upstream release version for wheels with a local version suffix.
- **Artifact integrity.** The locked SHA-256 values matched 912 file records from 67 PyPI versions and 92 wheel hashes advertised by the official PyTorch indexes. The checked artifact records were not yanked.
- **Registry selection.** Both profiles use PyPI by default. Only the pinned PyTorch and torchvision packages can resolve from the explicitly assigned PyTorch indexes. The documented sync installs third-party wheels from the lock and disables third-party source builds. The project itself is built offline using the locked setuptools.
- **Incident review.** The locks do not contain `torchtriton`, the package involved in PyTorch's historical nightly-index supply-chain incident. The `httpx2` and `httpcore2` dependencies are expected through Hugging Face Hub's documented client migration. [PyTorch incident report](https://pytorch.org/blog/compromised-nightly-dependency/) / [Hugging Face Hub release notes](https://github.com/huggingface/huggingface_hub/releases/tag/v2.0.0)

Hash checks confirm the downloaded archives match the versions reviewed. Public advisory coverage can lag behind new incidents. This audit does not prove that packages are malware-free or cover the OS, GPU driver, bundled native libraries as independent components, model files, or dependencies installed outside these profiles.

## Installation verification

Both profiles installed from their locks on Windows with Python 3.12. Each passed 12 unit tests, ran a torchvision operation on its selected device, and generated text from Qwen3 0.6B GGUF with the Hugging Face Hub client in offline mode. The CUDA run used an RTX 4080. The audit includes the resolved Linux and macOS packages, but no native runtime tests were run on those systems.

## Repeat the audit

From the repository root, check that both locks still match their manifests and run the lock auditor:

```sh
uv lock --project environments/cpu --check
uv lock --project environments/cuda --check
python tools/audit_lock.py
```

For an update, change the exact project pin and corresponding build-group pins if needed. Regenerate both locks with `uv lock --project environments/cpu --no-build` and `uv lock --project environments/cuda --no-build`. Review registry and hash changes, rerun the auditor, then follow the [locked installation instructions](README.md#quick-start) and run `python -m unittest discover -s tests` inside each selected environment.
