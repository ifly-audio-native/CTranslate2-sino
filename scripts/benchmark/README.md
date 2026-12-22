# Reproducing the Whisper measurements

This procedure covers the five platforms in the [accuracy tables](../../docs/benchmark.md). For six-platform functional checks see the [user guide](../../docs/guide.md).

Use Linux, CPython 3.10 and a single visible accelerator. Install the [backend and frontend pair](../../docs/installation.md) first. Install lmdb, RapidFuzz and NumPy. MLU additionally uses SoundFile. Unset the [attention switches](../../docs/flash-attention.md). Do not use Python optimization flags. Run each configuration in a separate process from an empty output directory.

## Inputs

- Mount the converted Whisper directories at `/models/{model}` with the names used in [the tables](../../docs/benchmark.md), including the tokenizer. Provide `/inputs/jfk.flac` and `/inputs/scottish.wav`. Compare these files with [the reported hashes](../../docs/input-hashes.json). Models and recordings are not included. Override the mount points with `CT2_MODELS_DIR` and `CT2_INPUT_DIR` when they differ.
- Mount each LibriSpeech split at `/data/TEST_CLEAN` or `/data/TEST_OTHER`; override the root with `CT2_DATA_DIR`. The reference format uses a single data_0.lmdb file per split with UTF-8 utterance IDs as keys and FLAC bytes as values. The corresponding meta.origin.json has total_samples and a samples object indexed by ID. Each entry contains text, sample_rate (16000), num_samples and shard_id (0).
- For /data/TEST_CLEAN/meta.json, use seed 42 and populate samples from meta.origin.json in [the pinned order](clean-1000.txt). The ordered IDs, total sample count and reference words matter even if JSON whitespace differs. The reference checks the first-window sizes, actual encoder and generator batch sizes and full sample count.
- Each platform's recorded hashes identify the original inputs. The metadata and subset allow independent validation of data preparation. Without the matching long recording, report any substitute recording separately.

## Select a platform

| CT2_BENCH_PLATFORM | Device API | Synchronization |
| --- | --- | --- |
| ppu | cuda | cudaDeviceSynchronize |
| musa | cuda | musaDeviceSynchronize |
| mlu | mlu | cnrtSyncDevice |
| npu | ascend | aclrtSynchronizeDevice |
| dcu | cuda | hipDeviceSynchronize |

Make the runtime libraries discoverable in the SDK environment. Set CT2_CUDA_ALLOW_FP16=1 on DCU. Run from the repository root to set BENCH and then change to an empty directory. Select exactly one platform. The commands below cover all reported models.

```bash
set -eu
BENCH="$PWD/scripts/benchmark"
export CT2_BENCH_PLATFORM=ppu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset CT2_ASCEND_FUSED_ATTENTION CT2_MLU_COMPARE_CNNL_ENCODER_FA
unset CT2_MLU_COMPARE_CNNL_DECODER_FA CT2_MLU_COMPARE_CNNL_CACHED_KV
unset CT2_MLU_COMPARE_CNNL_CACHED_CROSS_ONLY
OUT="$(mktemp -d)"
cd "$OUT"
mkdir transcripts
for model in tiny tiny.en base.en small small.en distil-large-v3.5-ct2 large-v3
do
    python "$BENCH/single.py" wer "$model" TEST_CLEAN
    python "$BENCH/single.py" wer "$model" TEST_OTHER
    python "$BENCH/single.py" long "$model"
done
for model in tiny small large-v3
do
    python "$BENCH/batch.py" batch "$model" 1 off
    python "$BENCH/batch.py" batch "$model" 32 off
done
python "$BENCH/summarize.py" > results.json
echo "$OUT/results.json"
```

For a short check before a full run, append trace to one batch command. This processes one group without writing result files. Preserve the JSON and JSONL outputs for reproducibility. The summarizer checks coverage and calculates unrounded results. To score only a complete subset for one model, use --model with its name.

## Scoring

Use all utterances in each split when calculating word error rate. Keep the original order and model files for a reproducible comparison. Each batch configuration uses the median of three runs.
