#!/usr/bin/env bash
# ==============================================================================
# Build a Portable, Checksummed `.tar.zst` Installer Bundle for a New Computer
# ==============================================================================
# Usage:
#   ./build-bundle.sh
#   ./build-bundle.sh --include-local-nvdriver
#   ./build-bundle.sh --include-local-nvdriver --include-cached-models
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
OUT_DIR="${SCRIPT_DIR}/dist"
OUT_FILE=""
INCLUDE_LOCAL_NVDRIVER=0
LOCAL_NVDRIVER_DIR="$(dirname "$REPO_ROOT")/nvdriver"
INCLUDE_CACHED_MODELS=0
LOCAL_KEYSTONE_DIR="${REPO_ROOT}/keystone"

usage() {
  cat <<'EOF'
Usage: ./build-bundle.sh [OPTIONS]

Options:
  --include-local-nvdriver     Bundle the nvdriver checkout that lies next to this repository (../../nvdriver
                               from this folder; excluding target/ & .git/) so local Blackwell RTX 5070 /
                               620.85.02 patches transfer offline
  --nvdriver-dir <path>        Override local nvdriver checkout path
  --include-cached-models      Also bundle the ONNX/Whisper/Ollama model caches (run as root). This saves the
                               model downloads only: OS packages, the Rust toolchain and the container
                               images still need Internet on the new computer
  --keystone-dir <path>        Override the local Keystone directory the model caches are read from
                               (default: ../keystone from this folder)
  --output <file.tar.zst>      Custom output archive path (default: ./dist/keystone-nvdriver-appliance.tar.zst)
  -h, --help                   Show help
EOF
}

# A value must follow, and it must not be the next option (which would silently be swallowed).
need_val() { [ "$#" -ge 2 ] && [ "${2#--}" = "$2" ] || { echo "Option $1 requires a value" >&2; exit 2; }; }

while [ "$#" -gt 0 ]; do
  case "$1" in
    --include-local-nvdriver) INCLUDE_LOCAL_NVDRIVER=1; shift ;;
    --nvdriver-dir)           need_val "$@"; LOCAL_NVDRIVER_DIR="$2"; shift 2 ;;
    --include-cached-models)  INCLUDE_CACHED_MODELS=1; shift ;;
    --keystone-dir)           need_val "$@"; LOCAL_KEYSTONE_DIR="$2"; shift 2 ;;
    --output)                 need_val "$@"; OUT_FILE="$2"; shift 2 ;;
    -h|--help)                usage; exit 0 ;;
    *)                        echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$OUT_FILE" ]; then
  OUT_FILE="${OUT_DIR}/keystone-nvdriver-appliance.tar.zst"
fi
OUT_FILE="$(readlink -m "$OUT_FILE")"
mkdir -p "$(dirname "$OUT_FILE")"

STAGE_ROOT="$(mktemp -d -t keystone-bundle-XXXXXX)"
trap 'rm -rf "$STAGE_ROOT"' EXIT

PKG_STAGE="${STAGE_ROOT}/keystone-appliance-installer"
mkdir -p "${PKG_STAGE}"

cp -a "${SCRIPT_DIR}/install-appliance.sh" "${PKG_STAGE}/"
cp -a "${SCRIPT_DIR}/build-bundle.sh"      "${PKG_STAGE}/"
cp -a "${SCRIPT_DIR}/files"                "${PKG_STAGE}/"
[ -f "${SCRIPT_DIR}/README.md" ] && cp -a "${SCRIPT_DIR}/README.md" "${PKG_STAGE}/"
# A source tree that is read-only by mode would leave a stage that can be neither cleaned nor removed
chmod -R u+w "${PKG_STAGE}"
# Bytecode left behind by running the tools or the tests in the source tree is not part of the bundle
find "${PKG_STAGE}/files" \( -name __pycache__ -o -name '*.pyc' \) -prune -exec rm -rf {} +
chmod 0755 "${PKG_STAGE}/install-appliance.sh" "${PKG_STAGE}/build-bundle.sh"

if [ "$INCLUDE_LOCAL_NVDRIVER" = "1" ]; then
  if [ ! -d "$LOCAL_NVDRIVER_DIR" ]; then
    echo "ERROR: Local nvdriver directory not found: $LOCAL_NVDRIVER_DIR" >&2
    exit 1
  fi
  echo "==> Snapshotting local nvdriver source from ${LOCAL_NVDRIVER_DIR} ..."
  mkdir -p "${PKG_STAGE}/vendor"
  tar -C "$LOCAL_NVDRIVER_DIR" \
    --exclude='./target' \
    --exclude='./.git' \
    --exclude='./captures' \
    --exclude='./trial_test.log' \
    -I 'zstd -3' \
    -cf "${PKG_STAGE}/vendor/nvdriver.tar.zst" .
fi

CACHE_TAR_ARGS=()
if [ "$INCLUDE_CACHED_MODELS" = "1" ]; then
  echo "==> Bundling cached AI models from ${LOCAL_KEYSTONE_DIR} (this may create a multi-GB archive)..."
  LOCAL_KEYSTONE_DIR="$(readlink -m "$LOCAL_KEYSTONE_DIR")"
  # On an appliance state/ is 0700 for the container user and ollama/ holds root-only files. Stop
  # before anything is written instead of building a bundle that lacks a cache.
  root_hint=""
  [ "$(id -u)" -eq 0 ] || root_hint=" (--include-cached-models must run as root: state/ and ollama/ are not readable otherwise)"
  for cache in state/models whisper-cache ollama; do
    if [ -L "${LOCAL_KEYSTONE_DIR}/${cache}" ]; then
      echo "ERROR: ${LOCAL_KEYSTONE_DIR}/${cache} is a symbolic link; tar would store the link, not the models. Point --keystone-dir at a tree with real cache directories." >&2
      exit 1
    fi
    if [ ! -d "${LOCAL_KEYSTONE_DIR}/${cache}" ]; then
      echo "ERROR: Model cache not found: ${LOCAL_KEYSTONE_DIR}/${cache}${root_hint}" >&2
      exit 1
    fi
  done
  CACHE_DIRS=("${LOCAL_KEYSTONE_DIR}/state/models" "${LOCAL_KEYSTONE_DIR}/whisper-cache" "${LOCAL_KEYSTONE_DIR}/ollama")
  unreadable="$(find "${CACHE_DIRS[@]}" ! -type l ! -name 'id_ed25519*' ! -readable -print -quit 2>&1 || true)"
  if [ -n "$unreadable" ]; then
    echo "ERROR: Model cache not readable: ${unreadable}${root_hint}" >&2
    exit 1
  fi
  # Model weights barely compress, so the archive needs about as much room as the caches themselves
  need_kb="$(du -sck --exclude='id_ed25519*' "${CACHE_DIRS[@]}" | tail -n 1 | cut -f1)"
  avail_kb="$(df -Pk "$(dirname "$OUT_FILE")" | awk 'NR==2 {print $4}')"
  if [ "$avail_kb" -lt "$need_kb" ]; then
    echo "ERROR: Not enough free space in $(dirname "$OUT_FILE") for the model caches: $((need_kb / 1024)) MB needed, $((avail_kb / 1024)) MB free" >&2
    exit 1
  fi
  # Archived in place (no copy into the stage, which is on /tmp and often RAM-backed) and renamed to
  # the vendor/models-cache layout install-appliance.sh expects. Ollama's private key stays behind.
  CACHE_TAR_ARGS=(
    --exclude='id_ed25519*'
    --transform='s,^models,keystone-appliance-installer/vendor/models-cache/onnx,S'
    --transform='s,^whisper-cache,keystone-appliance-installer/vendor/models-cache/whisper-cache,S'
    --transform='s,^ollama,keystone-appliance-installer/vendor/models-cache/ollama,S'
    -C "${LOCAL_KEYSTONE_DIR}/state" models
    -C "${LOCAL_KEYSTONE_DIR}" whisper-cache ollama
  )
fi

echo "==> Compressing installer bundle -> ${OUT_FILE} ..."
tar_rc=0
# Root unpacks and runs this on the new computer. Owner 0: the files would otherwise belong to whoever has the build
# account's user id there. No write permission for group and others on any entry (the installer, vendor/ with the
# driver source, the model caches): nobody else may be able to swap a script or the driver source in it.
tar -C "$STAGE_ROOT" --owner=0 --group=0 --numeric-owner --mode='go-w' -I 'zstd -6' -cf "$OUT_FILE" "keystone-appliance-installer" "${CACHE_TAR_ARGS[@]}" || tar_rc=$?
if [ "$tar_rc" -ne 0 ]; then
  # tar has overwritten the archive of an earlier build, so its checksum file goes as well
  rm -f "$OUT_FILE" "${OUT_FILE}.sha256"
  # tar exits 1 when a file changed or disappeared while it was read; only the live caches can do that
  if [ "$tar_rc" -eq 1 ] && [ "$INCLUDE_CACHED_MODELS" = "1" ]; then
    echo "ERROR: a model cache changed while it was archived (is a model being downloaded?). Wait for it to finish, or stop the stack, and run again." >&2
  else
    echo "ERROR: Could not write ${OUT_FILE}; no bundle was produced" >&2
  fi
  exit 1
fi
# Recorded by file name, so the checksum still verifies after both files are copied elsewhere
( cd "$(dirname "$OUT_FILE")" && sha256sum "$(basename "$OUT_FILE")" > "$(basename "$OUT_FILE").sha256" )

SIZE_HUMAN="$(du -h "$OUT_FILE" | awk '{print $1}')"
echo "[OK] Built portable installer archive: ${OUT_FILE} (${SIZE_HUMAN})"
echo "[OK] SHA-256 checksum written to     : ${OUT_FILE}.sha256"
