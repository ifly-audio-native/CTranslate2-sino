#!/usr/bin/env bash
# Run from a Linux host with a local image. No automatic pulls or privileged mode.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform=${1:?usage: bash docker/run.sh PLATFORM [env|smoke|integration]}
suite=${2:-smoke}
card=${CARD:-0}
engine=${ENGINE:-docker}
: "${CT2_IMAGE:?set CT2_IMAGE to a local image or pulled digest}"
[[ "$card" =~ ^[0-9]+$ ]] || { echo 'CARD must be a device index' >&2; exit 2; }
case "$suite" in env|smoke|integration) ;; *) echo 'Unknown suite' >&2; exit 2;; esac
case "$engine" in docker|podman) ;; *) echo 'Use docker or podman' >&2; exit 2;; esac

opts=(--rm --pull=never --network none --read-only --security-opt=no-new-privileges
      --tmpfs /tmp:rw,exec,nosuid,nodev,mode=1777,size=5g --shm-size 2g --workdir /tmp
      --mount "type=bind,src=$root/scripts,dst=/src/scripts,readonly"
      --mount "type=bind,src=$root/VERSION,dst=/src/VERSION,readonly"
      -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1
      -e PIP_DISABLE_PIP_VERSION_CHECK=1 -e PIP_NO_CACHE_DIR=1
      -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1)
if [[ $platform != nvidia ]]; then
  : "${WHEELS:?set WHEELS to the directory with SHA256SUMS and both wheels}"
  opts+=(--mount "type=bind,src=$WHEELS,dst=/wheels,readonly")
fi
if [[ $suite != env ]]; then
  : "${MODELS:?set MODELS to the parent directory of tiny and other models}"
  : "${JFK:?set JFK to the verified jfk.flac}"
  opts+=(--mount "type=bind,src=$MODELS,dst=/models,readonly"
         --mount "type=bind,src=$JFK,dst=/input/jfk.flac,readonly")
fi
if [[ -n ${WHEELHOUSE:-} ]]; then
  opts+=(--mount "type=bind,src=$WHEELHOUSE,dst=/wheelhouse,readonly")
fi

case "$platform" in
  ppu)
    opts+=(--device /dev/alixpu --device /dev/alixpu_ctl --device "/dev/alixpu_ppu$card")
    if [[ $engine == podman ]]; then opts+=(--userns keep-id --group-add keep-groups); fi
    ;;
  musa)
    opts+=(--runtime=mthreads -e MTHREADS_VISIBLE_DEVICES="$card" -e MUSA_VISIBLE_DEVICES=0
           --group-add 44 --group-add 109)
    ;;
  mlu)
    opts+=(--device "/dev/cambricon_dev$card" --device /dev/cambricon_ctl
           --device "/dev/cambricon_ipcm$card")
    ;;
  npu)
    opts+=(--device "/dev/davinci$card" --device /dev/davinci_manager --device /dev/devmm_svm
           --device /dev/hisi_hdc -e ASCEND_RT_VISIBLE_DEVICES=0 -e ASCEND_PROCESS_LOG_PATH=/tmp/ascend/log
           --mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly
           --mount type=bind,src=/usr/local/dcmi,dst=/usr/local/dcmi,readonly
           --mount type=bind,src=/etc/ascend_install.info,dst=/etc/ascend_install.info,readonly)
    ;;
  dcu)
    : "${RENDER:?set RENDER to the render node matching the selected DCU PCI address}"
    [[ $RENDER =~ ^/dev/dri/renderD[0-9]+$ ]] || { echo 'Invalid RENDER' >&2; exit 2; }
    if [[ ${DRY_RUN:-0} == 1 ]]; then
      kfd_gid=KFD_GID
      render_gid=RENDER_GID
    else
      kfd_gid=$(stat -c %g /dev/kfd)
      render_gid=$(stat -c %g "$RENDER")
    fi
    opts+=(--device /dev/kfd --device "$RENDER" --cap-drop ALL --user 65534:65534
           --group-add "$kfd_gid" --group-add "$render_gid"
           -e HIP_VISIBLE_DEVICES=0 -e CT2_CUDA_ALLOW_FP16=1)
    ;;
  nvidia) opts+=(--gpus "device=$card") ;;
  *) echo 'Expected ppu, musa, mlu, npu, dcu or nvidia' >&2; exit 2 ;;
esac
cmd=("$engine" run "${opts[@]}" --entrypoint /bin/bash "$CT2_IMAGE"
     /src/scripts/verify/container.sh "$platform" "$suite")
if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; exit 0; fi
exec "${cmd[@]}"
