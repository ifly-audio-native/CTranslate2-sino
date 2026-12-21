# Security policy

## Supported versions

Security fixes are provided for the latest release tag only. Because each release ships
platform-specific binary wheels, a fix may require a rebuild of the affected backend; the
release notes will list which wheels were replaced and by which build tag.

## Reporting a vulnerability

Do not open a public issue for a vulnerability.

Use the private reporting form in this repository’s Security tab. Include the following details.

- affected wheel filename and SHA256;
- platform, driver, SDK and Python version;
- a minimal reproducer with public inputs;
- impact assessment (memory disclosure, crash, code execution, denial of service).

We aim to acknowledge within 5 working days and to publish an advisory together with a fixed
release. Please give us 90 days before any public disclosure.

## Scope

In scope: the C++ engine, the Python bindings, the packaged faster-whisper frontend, and the
build scripts in this repository.

Out of scope: vulnerabilities in vendor drivers, SDKs, runtimes, model weights, or the
upstream CTranslate2 and faster-whisper projects. Report those upstream or to the vendor.
