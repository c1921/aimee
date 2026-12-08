#!/usr/bin/env bash
set -euo pipefail

# Offline / Dev-host Release builder for aimee-gateway targeting Ubuntu 24.04 x86_64.
# Usage:
#   ./scripts/build-gateway.sh [--matrix] [--offline] [--vendor] [--bootstrap-rust]

REPO_ROOT="${AIMEE_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
GATEWAY_DIR="${REPO_ROOT}/gateway"
DIST_DIR="${REPO_ROOT}/dist/linux-x86_64"

ENABLE_MATRIX=0
OFFLINE_MODE=0
DO_VENDOR=0
BOOTSTRAP_RUST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --matrix)
      ENABLE_MATRIX=1
      shift
      ;;
    --offline)
      OFFLINE_MODE=1
      shift
      ;;
    --vendor)
      DO_VENDOR=1
      shift
      ;;
    --bootstrap-rust)
      BOOTSTRAP_RUST=1
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -f "${HOME}/.cargo/env" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/.cargo/env"
fi

if ! command -v cargo >/dev/null 2>&1; then
  if [[ "${BOOTSTRAP_RUST}" -eq 1 ]]; then
    echo "[build-gateway] Installing minimal Rust toolchain via rustup (user-space, no sudo)..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
    # shellcheck disable=SC1091
    source "${HOME}/.cargo/env"
  else
    echo "cargo not found in PATH. Re-run with --bootstrap-rust or install rustup." >&2
    exit 1
  fi
fi

TARGET_TRIPLE="x86_64-unknown-linux-gnu"
rustup target add "${TARGET_TRIPLE}" >/dev/null 2>&1 || true

# Use native Linux ext4 staging + target dir when running under WSL (/mnt/*)
# to avoid slow 9P DrvFS I/O and Windows WSL performance toast warnings.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${HOME}/.cache/aimee-gateway-target}"
BUILD_DIR="${GATEWAY_DIR}"

if [[ "${GATEWAY_DIR}" == /mnt/* ]]; then
  STAGE_DIR="${HOME}/.cache/aimee-gateway-src"
  mkdir -p "${STAGE_DIR}"
  rm -rf "${STAGE_DIR}/src" "${STAGE_DIR}/Cargo.toml" "${STAGE_DIR}/Cargo.lock" "${STAGE_DIR}/build.rs" "${STAGE_DIR}/.cargo"
  cp "${GATEWAY_DIR}/Cargo.toml" "${GATEWAY_DIR}/Cargo.lock" "${GATEWAY_DIR}/build.rs" "${STAGE_DIR}/"
  cp -r "${GATEWAY_DIR}/src" "${STAGE_DIR}/src"
  if [[ -d "${GATEWAY_DIR}/.cargo" ]]; then
    cp -r "${GATEWAY_DIR}/.cargo" "${STAGE_DIR}/.cargo"
  fi
  if [[ -d "${GATEWAY_DIR}/vendor" ]]; then
    rm -rf "${STAGE_DIR}/vendor"
    cp -r "${GATEWAY_DIR}/vendor" "${STAGE_DIR}/vendor"
  fi
  BUILD_DIR="${STAGE_DIR}"
fi

cd "${BUILD_DIR}"

if [[ "${DO_VENDOR}" -eq 1 ]]; then
  echo "[build-gateway] Vendoring crates into gateway/vendor/ for air-gapped offline builds..."
  mkdir -p "${BUILD_DIR}/.cargo"
  cargo vendor vendor > "${BUILD_DIR}/.cargo/config.toml"
  if [[ "${BUILD_DIR}" != "${GATEWAY_DIR}" ]]; then
    mkdir -p "${GATEWAY_DIR}/.cargo"
    rm -rf "${GATEWAY_DIR}/vendor"
    cp -r "${BUILD_DIR}/vendor" "${GATEWAY_DIR}/vendor"
    cp "${BUILD_DIR}/.cargo/config.toml" "${GATEWAY_DIR}/.cargo/config.toml"
  fi
  echo "[build-gateway] Vendored dependencies and wrote gateway/.cargo/config.toml"
fi

CARGO_ARGS=(build --release --locked --target "${TARGET_TRIPLE}")

if [[ "${ENABLE_MATRIX}" -eq 1 ]]; then
  if ! command -v cc >/dev/null 2>&1; then
    echo "Missing 'cc' (C compiler) required for --matrix bundled-sqlite build." >&2
    exit 1
  fi
  CARGO_ARGS+=(--features matrix)
fi

if [[ "${OFFLINE_MODE}" -eq 1 ]]; then
  CARGO_ARGS+=(--offline)
fi

echo "[build-gateway] Running: cargo ${CARGO_ARGS[*]}"
cargo "${CARGO_ARGS[@]}"

BIN_SRC="${CARGO_TARGET_DIR}/${TARGET_TRIPLE}/release/aimee-gateway"
mkdir -p "${DIST_DIR}"
cp "${BIN_SRC}" "${DIST_DIR}/aimee-gateway"
chmod +x "${DIST_DIR}/aimee-gateway"

(
  cd "${DIST_DIR}"
  sha256sum aimee-gateway > aimee-gateway.sha256
  tar -czf aimee-gateway-linux-x86_64.tar.gz aimee-gateway aimee-gateway.sha256
)

GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
GLIBC_VER="$(ldd --version 2>/dev/null | awk 'NR==1{print; exit}')"
GLIBC_VER="${GLIBC_VER:-unknown}"
RUSTC_VER="$(rustc --version)"

cat > "${DIST_DIR}/build-manifest.json" <<EOF
{
  "package": "aimee-gateway",
  "target": "${TARGET_TRIPLE}",
  "features": "$([[ ${ENABLE_MATRIX} -eq 1 ]] && echo "matrix" || echo "default")",
  "offline": $([[ ${OFFLINE_MODE} -eq 1 ]] && echo "true" || echo "false"),
  "git_sha": "${GIT_SHA}",
  "rustc": "${RUSTC_VER}",
  "builder_glibc": "${GLIBC_VER}",
  "built_at_utc": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
}
EOF

echo "[build-gateway] Release artifact ready:"
ls -lh "${DIST_DIR}"
cat "${DIST_DIR}/aimee-gateway.sha256"
