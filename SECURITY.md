# Security policy

## Supported versions

Security fixes are provided for the latest release tag only. Because each release ships
platform-specific binary wheels, a fix may require a rebuild of the affected backend; the
release notes will list which wheels were replaced and by which build tag.

## Reporting a vulnerability

Do not open a public issue for a vulnerability.

Use [Report a vulnerability](https://github.com/ifly-audio-native/CTranslate2-sino/security/advisories/new) in the repository’s Security tab. Sign in to GitHub to use the private form.

The repository maintainer is @iflytek2026. Keep vulnerability details, credentials and reproduction files out of public issues, discussions and pull requests.

Include the following information in the private report.

- Affected wheel filename and SHA256, or the source revision and build flags.
- Platform, driver, SDK and Python version.
- A minimal reproducer with public inputs.
- Impact and affected configurations.

We aim to acknowledge within 5 working days and to publish an advisory together with a fixed
release. Please give us 90 days before any public disclosure.

## Scope

In scope: the C++ engine, the Python bindings, the packaged faster-whisper frontend, and the
build scripts in this repository.

Out of scope: vulnerabilities in vendor drivers, SDKs, runtimes, model weights, or the
upstream CTranslate2 and faster-whisper projects. Report those upstream or to the vendor.
