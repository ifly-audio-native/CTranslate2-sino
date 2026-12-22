# faster-whisper for ctranslate2-sino

This integration is based on [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) 1.2.1. It preserves the Python API and keeps the end-of-text token available during automatic token suppression. It also handles encoder output placement for multi-device Ascend inference.

Download the [v1.0.0 assets](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0). Install the frontend wheel together with the CTranslate2 wheel for your accelerator. Use a local converted Whisper model with its tokenizer. See the [installation guide](../docs/installation.md) in the source distribution. Upstream notices are preserved in LICENSE.
