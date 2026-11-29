#!/usr/bin/env bash
set -euo pipefail

# Inkling 2 Mini · CIRU Halo Agent (gfx1151) on AMD Strix Halo — one-command deploy.
#
# Order of operations: preflight -> build image (cached) -> download checkpoint
# (resumable, host-side) -> run container -> wait for /health -> print endpoints.
# Idempotent: re-running skips build/download and reports "already running" if
# the container is up.
#
# Precedence (highest first):
#   1. shell env vars already exported when you run ./start.sh
#   2. values in ./.env
#   3. inline defaults below

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  while IFS='=' read -r key value || [[ -n "${key}" ]]; do
    key="${key%$'\r'}"; value="${value%$'\r'}"
    key="${key#"${key%%[![:space:]]*}"}"; key="${key%"${key##*[![:space:]]}"}"
    [[ -z "${key}" || "${key}" == \#* ]] && continue
    if [[ -z "${!key:-}" ]]; then
      export "${key}=${value}"
    fi
  done < "${SCRIPT_DIR}/.env"
fi

IMAGE="${IMAGE:-inkling-mini-ciru-halo:v1.7.0}"
CONTAINER_NAME="${CONTAINER_NAME:-inkling-mini-ciru-halo}"
PORT="${PORT:-8080}"                          # host publish port (container listens on 18753)
MODEL_DIR="${MODEL_DIR:-${SCRIPT_DIR}/models}"
[[ "${MODEL_DIR}" = /* ]] || MODEL_DIR="${SCRIPT_DIR}/${MODEL_DIR}"
MODEL_DIR="$(realpath -m "${MODEL_DIR}")"  # absolute: the /models bind-mount and the DFLASH2_DIR guard both need it
CACHE_DIR="${CACHE_DIR:-${SCRIPT_DIR}/.cache}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/.inkling.log}"
READY_TIMEOUT="${READY_TIMEOUT:-3600}"        # seconds; cold first boot is ~65 s + Triton build

HF_MODEL="${HF_MODEL:-jcbtc/Inkling-2-Mini-CIRU-Halo-Agent-gfx1151}"
HF_REVISION="${HF_REVISION:-}"                # empty = latest; pin a commit for reproducibility

# Launch profile (empty SEQ_S/KV_MIB = let serve.sh derive them).
MODE="${MODE:-vision}"
CONTEXT="${CONTEXT:-1048576}"
SEQ_S="${SEQ_S:-}"
KV_MIB="${KV_MIB:-}"
BATCH_TOKENS="${BATCH_TOKENS:-4096}"
TOOLS="${TOOLS:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"                  # extra serve.sh flags, no '=' inside
# DFlash 2 drafter (separate ~942 MiB checkpoint, host-side download)
DFLASH2="${DFLASH2:-1}"                                  # 1 = DFlash 2 default; 0 = DSpark
DFLASH2_DIR="${DFLASH2_DIR:-${MODEL_DIR}/dflash2}"         # drafter lives inside the checkpoint dir
# A relative DFLASH2_DIR is resolved against the repo root (start.sh's location),
# matching the .env.sample example (./models/dflash2).
[[ "${DFLASH2_DIR}" = /* ]] || DFLASH2_DIR="${SCRIPT_DIR}/${DFLASH2_DIR}"
DFLASH2_DIR="$(realpath -m "${DFLASH2_DIR}")"
HF_DFLASH2_MODEL="${HF_DFLASH2_MODEL:-incoai/Inkling-2-Mini-DFlash2}"
HF_DFLASH2_REVISION="${HF_DFLASH2_REVISION:-}"           # empty = latest

# ---- preflight ---------------------------------------------------------------
command -v podman >/dev/null 2>&1 || { echo "podman is not on PATH"; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "curl is not on PATH"; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "python3 is not on PATH"; exit 1; }

[[ -e /dev/kfd && -d /dev/dri ]] || { echo "ERROR: /dev/kfd and/or /dev/dri not found — AMD GPU driver not loaded"; exit 1; }
if ! id -nG | grep -qw render; then
  echo "warning: current user is not in the 'render' group; rootless /dev/kfd access may fail"
fi

# memlock: informational only. Rootless podman clamps --ulimit memlock to the
# user session's hard limit; the flag below takes effect if it's already raised.
# If the engine later dies with HSA "Cannot allocate memory" pin errors, raise it
# once (optional, needs sudo — see README troubleshooting).
MEMLOCK_HARD="$(systemctl show "user@$(id -u).service" -p LimitMEMLOCK --value 2>/dev/null || echo unknown)"
if [[ "${MEMLOCK_HARD}" != "infinity" ]]; then
  echo "note: user session memlock limit is '${MEMLOCK_HARD}' (not infinity)"
  echo "      if you see HSA pin errors at runtime, raise it once (see README troubleshooting)"
fi

# ---- image -----------------------------------------------------------------
if podman image exists "${IMAGE}"; then
  echo "Image ${IMAGE} exists; skipping build."
else
  echo "Building image ${IMAGE} ..."
  # --format docker: the Containerfile's HEALTHCHECK is ignored under the
  # default OCI format (podman warns and drops it).
  podman build \
    --format docker \
    -f "${SCRIPT_DIR}/Containerfile" \
    -t "${IMAGE}" \
    "${SCRIPT_DIR}"
  echo "[$(date -Is)] image ${IMAGE} built"
fi

# ---- model checkpoint (host-side, resumable) ---------------------------------
if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
  echo "Model not found at ${MODEL_DIR} — downloading ${HF_MODEL} ..."
  mkdir -p "${MODEL_DIR}"

  # --revision must be omitted (not passed empty): the CLIs reject ''.
  REV_ARGS=()
  if [[ -n "${HF_REVISION}" ]]; then REV_ARGS=(--revision "${HF_REVISION}"); fi

  # Try the modern `hf` CLI first, then the legacy `huggingface-cli`, then a
  # Python one-liner for hosts with only the huggingface_hub package. Downloads
  # are already resumable, so no --resume-download is passed (the current `hf`
  # CLI has no such flag).
  if command -v hf >/dev/null 2>&1; then
    hf download "${HF_MODEL}" "${REV_ARGS[@]}" --local-dir "${MODEL_DIR}"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${HF_MODEL}" "${REV_ARGS[@]}" --local-dir "${MODEL_DIR}"
  elif python3 -c "import huggingface_hub" 2>/dev/null; then
    HF_REVISION_ENV="${HF_REVISION}" MODEL_DIR_ENV="${MODEL_DIR}" HF_MODEL_ENV="${HF_MODEL}" python3 -c "
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id=os.environ['HF_MODEL_ENV'],
    revision=os.environ.get('HF_REVISION_ENV') or None,
    local_dir=os.environ['MODEL_DIR_ENV'],
)
"
  else
    echo "ERROR: hf, huggingface-cli or huggingface_hub not available on host."
    echo "       Install with:  pip install huggingface_hub[cli]"
    echo "       Or manually download the model to ${MODEL_DIR}"
    exit 1
  fi

  # The release ships WEIGHTS.sha256; hashing ~23 GB takes a few minutes, so this
  # runs only on a fresh download. A truncated transfer is the usual cause of a
  # mismatch.
  if [[ -f "${MODEL_DIR}/WEIGHTS.sha256" ]]; then
    echo "Verifying checkpoint checksums ..."
    if ! (cd "${MODEL_DIR}" && sha256sum --quiet -c WEIGHTS.sha256); then
      echo "ERROR: WEIGHTS.sha256 check failed — the download is truncated or corrupt."
      echo "       Delete ${MODEL_DIR} and re-run ./start.sh."
      exit 1
    fi
  fi

else
  echo "Model checkpoint found at ${MODEL_DIR}; skipping download."
fi

# Verify every marker serve.sh needs at launch — after a fresh download or on
# an existing checkpoint (interrupted manual download, partial copy). A missing
# or zero-byte file otherwise dies inside the container with an opaque "missing
# fitted expert weights" / "Checkpoint files missing" error; catching it here
# names the exact file. -s (non-empty) matches serve.sh's launch check.
marker_files=(
  config.json
  model.safetensors.index.json
  model-00001-of-00001.safetensors
  mtp.safetensors
  tiktoken/tokenizer.model
  optimized-weights/final-layers/layer20-c1.safetensors
  optimized-weights/final-layers/layer21-c1.safetensors
  optimized-weights/final-layers/layer22-c1.safetensors
  optimized-weights/final-layers/layer23-c1.safetensors
)
for marker in "${marker_files[@]}"; do
  if [[ ! -s "${MODEL_DIR}/${marker}" ]]; then
    echo "ERROR: ${marker} is missing or empty in ${MODEL_DIR} — the checkpoint is incomplete."
    echo "       Resume the download (it is resumable), e.g.:"
    echo "         hf download ${HF_MODEL} --local-dir ${MODEL_DIR}"
    echo "       Or delete ${MODEL_DIR} and re-run ./start.sh."
    exit 1
  fi
done
echo "[$(date -Is)] model checkpoint ready at ${MODEL_DIR}"

# ---- DFlash 2 drafter (host-side, resumable) ─────────────────────────────────
# Separate ~942 MiB checkpoint, no checksum manifest upstream. Lives inside the
# checkpoint dir and rides the same ro /models mount as the base weights.
if [[ "${DFLASH2}" == "1" ]]; then
  # The drafter rides the ro /models bind-mount: it must live under MODEL_DIR.
  case "${DFLASH2_DIR}" in
    "${MODEL_DIR}"/*) ;;
    *) echo "ERROR: DFLASH2_DIR=${DFLASH2_DIR} is not under MODEL_DIR=${MODEL_DIR} — the drafter must stay on the ro /models mount"; exit 1 ;;
  esac
  if [[ ! -s "${DFLASH2_DIR}/config.json" || ! -s "${DFLASH2_DIR}/model.safetensors" ]]; then
    echo "Drafter not found at ${DFLASH2_DIR} — downloading ${HF_DFLASH2_MODEL} ..."
    mkdir -p "${DFLASH2_DIR}"
    REV_ARGS=()
    [[ -n "${HF_DFLASH2_REVISION}" ]] && REV_ARGS=(--revision "${HF_DFLASH2_REVISION}")
    if command -v hf >/dev/null 2>&1; then
      hf download "${HF_DFLASH2_MODEL}" "${REV_ARGS[@]}" --local-dir "${DFLASH2_DIR}"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      huggingface-cli download "${HF_DFLASH2_MODEL}" "${REV_ARGS[@]}" --local-dir "${DFLASH2_DIR}"
    elif python3 -c "import huggingface_hub" 2>/dev/null; then
      HF_MODEL_ENV="${HF_DFLASH2_MODEL}" HF_REVISION_ENV="${HF_DFLASH2_REVISION}" MODEL_DIR_ENV="${DFLASH2_DIR}" python3 -c "
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id=os.environ['HF_MODEL_ENV'], revision=os.environ.get('HF_REVISION_ENV') or None, local_dir=os.environ['MODEL_DIR_ENV'])
"
    else
      echo "ERROR: hf, huggingface-cli or huggingface_hub not available on host."
      exit 1
    fi
  fi
  for marker in config.json model.safetensors; do
    if [[ ! -s "${DFLASH2_DIR}/${marker}" ]]; then
      echo "ERROR: download completed but ${marker} is missing from ${DFLASH2_DIR}"
      exit 1
    fi
  done
  echo "[$(date -Is)] DFlash 2 drafter ready at ${DFLASH2_DIR}"
fi

# ---- container lifecycle (idempotent) ----------------------------------------
if podman ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  if podman ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "Container ${CONTAINER_NAME} is already running"
    exit 0
  fi
  # Stopped container exists — remove it so we can recreate with fresh config.
  echo "Removing stopped container ${CONTAINER_NAME} ..."
  podman rm "${CONTAINER_NAME}" >/dev/null
fi

mkdir -p "${CACHE_DIR}"

echo "Starting ${CONTAINER_NAME} (port: ${PORT} -> 18753, model: ${MODEL_DIR})"
echo "Model: ${MODEL_DIR} -> /models (ro)   Cache: ${CACHE_DIR} -> /cache"

# --ipc host is load-bearing (GPU runtime dies at startup without it; no
# shm_size substitutes). --group-add keep-groups carries the host render group
# into the rootless container for /dev/kfd. :z relabels binds for SELinux.
#
# Array, not an inline ${VAR:+...} expansion: EXTRA_ARGS holds spaces, and a
# word-split expansion would hand podman one -e per whitespace token.
env_args=(
  -e MODEL_PATH=/models
  -e INKLING_MODE="${MODE}"
  -e INKLING_CONTEXT="${CONTEXT}"
  -e INKLING_SEQS="${SEQ_S}"
  -e INKLING_KV_MIB="${KV_MIB}"
  -e INKLING_BATCH_TOKENS="${BATCH_TOKENS}"
  -e INKLING_TOOLS="${TOOLS}"
)
[[ -n "${EXTRA_ARGS}" ]] && env_args+=(-e "INKLING_EXTRA_ARGS=${EXTRA_ARGS}")
[[ "${DFLASH2}" == "1" ]] && env_args+=(-e "INKLING_DFLASH2_MODEL=/models/${DFLASH2_DIR#${MODEL_DIR}/}")

podman run -d \
  --name "${CONTAINER_NAME}" \
  --device /dev/kfd --device /dev/dri \
  --group-add keep-groups \
  --ipc host \
  --ulimit memlock=-1:-1 \
  -p "${PORT}:18753" \
  -v "${MODEL_DIR}:/models:ro,z" \
  -v "${CACHE_DIR}:/cache:z" \
  "${env_args[@]}" \
  "${IMAGE}" \
  >/dev/null

echo "Spawned container ${CONTAINER_NAME}"

# ---- readiness ---------------------------------------------------------------
log_follow_pid=""
cleanup() {
  if [[ -n "${log_follow_pid}" ]]; then
    # The follower runs in its own process group (setsid below): signal the whole
    # group so `podman logs -f` dies together with `tee`. Killing only the
    # pipeline's last pid leaves podman alive, and the `wait` below then blocks
    # forever right after a successful start.
    kill -- "-${log_follow_pid}" 2>/dev/null \
      || kill "${log_follow_pid}" 2>/dev/null || true
    wait "${log_follow_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# Stream the engine log to the terminal AND record it in .inkling.log.
# setsid isolates the `podman logs -f | tee` pipeline in its own process group so
# cleanup can reap both ends (see above); without it, start.sh never returns.
setsid bash -c 'podman logs -f "$1" 2>&1 | tee -a "$2"' _ "${CONTAINER_NAME}" "${LOG_FILE}" &
log_follow_pid=$!

READY_URL="http://127.0.0.1:${PORT}/health"
echo "Waiting for HTTP readiness at ${READY_URL} (timeout ${READY_TIMEOUT}s)"
deadline=$(( $(date +%s) + READY_TIMEOUT ))
heartbeat=0
until curl -fsS "${READY_URL}" >/dev/null 2>&1; do
  if ! podman ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "Container exited before becoming ready"
    tail -n 200 "${LOG_FILE}" || true
    exit 1
  fi
  if (( $(date +%s) >= deadline )); then
    echo "Timed out after ${READY_TIMEOUT}s waiting for readiness"
    tail -n 200 "${LOG_FILE}" || true
    exit 1
  fi
  # The log itself is streaming above; only a light heartbeat every ~30s.
  if (( heartbeat % 6 == 0 )); then
    echo "  still starting..."
  fi
  heartbeat=$((heartbeat + 1))
  sleep 5
done

echo "Inkling 2 Mini CIRU Halo Agent is ready"
echo "OpenAI base URL: http://127.0.0.1:${PORT}/v1"
[[ "${DFLASH2}" == "1" ]] && echo "DFlash 2 drafter: active (${DFLASH2_DIR} -> /models/${DFLASH2_DIR#${MODEL_DIR}/}, ro)"
echo "Served model id: main"
echo "Check model id:  curl -s http://127.0.0.1:${PORT}/v1/models | jq -r '.data[0].id'"
echo "Run smoke suite: podman exec ${CONTAINER_NAME} /opt/inkling/venv/bin/python /opt/inkling/runtime/scripts/smoke-test.py --base-url http://127.0.0.1:18753/v1 --model main --check-tools"
