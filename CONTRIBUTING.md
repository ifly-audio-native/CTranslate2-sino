# Contributing

Start with a focused issue describing the accelerator, architecture, driver, SDK, Python version, package hashes (or source commit and build flags) and a minimal reproducer with public inputs. Remove credentials, private registry names and local paths.

See the [testing guide](docs/testing.md) for offline regression checks and a sanitized report example. Send security reports through the [private process](SECURITY.md).

Keep frontend changes in faster-whisper and engine changes in the native tree. Build only the affected backends first. For behavior changes include a regression test and show pre-change and post-change text, timestamps and device selection. For performance changes report the input hashes, timing boundaries, warmup and raw repetitions. Keep regression evidence for normal attention and any affected fused path.

Run the relevant C++ tests with ctest from a test-enabled build and run the relevant Python tests in an isolated environment. Document skipped hardware tests and their prerequisites. Do not commit models, wheels, SDKs or traces. Preserve upstream copyright notices and identify third-party dependencies.
