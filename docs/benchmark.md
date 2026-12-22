# Whisper transcription accuracy · v1.0.0

These LibriSpeech scores were measured with the original evaluation builds before the batch optimizations. The refreshed wheels were checked separately on JFK audio. See the [release notes](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0).

LibriSpeech word error rate (WER) for seven models on five accelerators. Each run uses one device, FP16, faster-whisper 1.2.1 and FlashAttention disabled. Lower WER indicates fewer word errors.

## 1. Test environment

| Platform | Accelerator | Device memory | SDK | Python | Precision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| PPU | T-Head ZW810E | 97,920 MiB | PPU SDK 1.5.0-c4d23a | 3.10.13 | FP16 |
| MUSA | MTT S5000 | 81,920 MiB | MUSA 4.3.6 | 3.10.12 | FP16 |
| MLU | Cambricon MLU590-M9 | 98,304 MiB | CNRT 7.5.0 / CNNL 2.2.1 | 3.10.12 | FP16 |
| NPU | Ascend 910B3 | 64 GiB | CANN 8.5.0 | 3.10.12 | FP16 |
| DCU | Hygon BW1000 (gfx936) | 65,520 MiB | DTK 26.04.rc4 | 3.10.16 | FP16 |

The [platform guide](supported-platforms.md) lists drivers and dependencies. PPU, MUSA, MLU and NPU use CTranslate2 4.9.3. DCU uses the Hygon 4.8.3 backend.

## 2. Models and datasets

Model weights match across platforms. For tiny and large-v3, compare scores within each tokenizer group. PPU and MUSA share one tokenizer, and MLU, NPU and DCU share another. See the [input SHA256 list](input-hashes.json) for exact files.

- LibriSpeech test-clean contains 2,620 utterances and 52,576 reference words. Test-other contains 2,939 utterances and 52,343 words.
- The [ordered Batch subset](../scripts/benchmark/clean-1000.txt) contains 1,000 test-clean utterances, 20,749 reference words and 120,903,761 samples at 16 kHz, or 7,556.4850625 seconds.

## 3. Evaluation methodology

Use one model worker, one CPU thread and one logical accelerator. For full WER use WhisperModel.transcribe on one file at a time with beam_size=5, best_of=1, temperature=0.0, language="en", task="transcribe", vad_filter=False, condition_on_previous_text=False, without_timestamps=False and word_timestamps=False. Warm up on the first three files, then score the entire split.

Match utterances by ID. Uppercase both texts, convert curly apostrophes to ASCII, replace characters outside A–Z, digits and apostrophes with spaces and split on whitespace. Compute word edit distance separately per utterance. Sum substitutions, deletions and insertions across the split and divide by all reference words, then multiply by 100. Every utterance contributes to the split totals.

## 4. Word error rate

### Test-clean · WER (%)

| Model | PPU | MUSA | MLU | NPU | DCU |
| :--- | ---: | ---: | ---: | ---: | ---: |
| tiny | 7.249 | 7.249 | 7.249 | 7.237 | 7.250 |
| tiny.en | 6.052 | 6.339 | 6.362 | 6.360 | 6.035 |
| base.en | 4.770 | 4.778 | 4.768 | 4.759 | 4.782 |
| small | 3.844 | 3.861 | 3.872 | 3.855 | 3.852 |
| small.en | 3.739 | 3.745 | 3.737 | 3.745 | 3.745 |
| distil-large-v3.5-ct2 | 2.960 | 2.960 | 2.954 | 2.942 | 2.956 |
| large-v3 | 3.146 | 3.142 | 3.150 | 3.140 | 3.146 |

### Test-other · WER (%)

| Model | PPU | MUSA | MLU | NPU | DCU |
| :--- | ---: | ---: | ---: | ---: | ---: |
| tiny | 15.549 | 15.553 | 15.536 | 15.588 | 15.551 |
| tiny.en | 14.432 | 14.443 | 14.426 | 14.458 | 14.428 |
| base.en | 10.895 | 10.892 | 10.922 | 10.920 | 10.888 |
| small | 7.837 | 7.823 | 7.839 | 7.839 | 7.848 |
| small.en | 7.319 | 7.317 | 7.319 | 7.327 | 7.315 |
| distil-large-v3.5-ct2 | 5.554 | 5.556 | 5.558 | 5.537 | 5.550 |
| large-v3 | 4.851 | 4.874 | 4.866 | 4.864 | 4.858 |

## 5. Batch sample WER

Same cross-utterance pipeline at B1 and B32, beam 1. Warm up on three utterances, then run the whole subset three times. Schedule the remaining windows only for utterances that need them. B32 has 31 full first-window batches and one of 8. Count each original sample once, excluding padding and reprocessing. Report the median WER of the three runs.

| Model | Batch | PPU | MUSA | MLU | NPU | DCU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | 1 | 10.603 | 10.608 | 10.617 | 10.637 | 10.608 |
| tiny | 32 | 10.598 | 10.603 | 10.603 | 10.627 | 10.613 |
| small | 1 | 4.232 | 4.232 | 4.236 | 4.227 | 4.246 |
| small | 32 | 4.232 | 4.241 | 4.232 | 4.227 | 4.241 |
| large-v3 | 1 | 3.321 | 3.350 | 3.321 | 3.321 | 3.345 |
| large-v3 | 32 | 3.321 | 3.321 | 3.321 | 3.321 | 3.345 |

## 6. Reproduction

1. Follow [installation](installation.md), use the matching device and reset the [attention switches](flash-attention.md). Use a new process for each model.
2. Match model, tokenizer, audio and metadata checksums against [input-hashes.json](input-hashes.json). Supply your own licensed model and audio files. The list fixes inputs without redistributing the audio.
3. Follow the [five-platform reference runner](../scripts/benchmark/README.md) for the LMDB layout, platform selector and commands. Preserve the order in clean-1000.txt and the documented scoring protocol.
4. Check sample counts, reference counts and the actual first-window batch sizes before comparing scores. Keep all scored output.
