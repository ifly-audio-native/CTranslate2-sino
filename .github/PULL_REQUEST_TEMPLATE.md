## What changed

<!-- One or two sentences. If this touches a backend, name the platform. -->

## Which platform

- [ ] PPU
- [ ] MUSA
- [ ] MLU
- [ ] NPU
- [ ] DCU
- [ ] platform-independent (docs, build, frontend)

## Verification

- [ ] Built only the affected backends
- [ ] `ctest` on a test-enabled build (or explained why it does not apply)
- [ ] Relevant Python tests in an isolated environment
- [ ] Text, timestamps and device selection compared before and after
- [ ] For performance changes: input hashes, timing boundaries, warmup and raw repetitions

## Compatibility

- [ ] Public imports and CLI stay unchanged
- [ ] No model, wheel, SDK, trace or credential committed
- [ ] Upstream copyright notices and third-party notices preserved
