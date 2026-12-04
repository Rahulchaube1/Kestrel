#!/usr/bin/env sh
# Kestrel Single-Binary Installer
# Usage: curl -fsSL https://raw.githubusercontent.com/Rahulchaube1/Kestrel/main/install.sh | sh
set -eu

REPO="Rahulchaube1/Kestrel"
INSTALL_DIR="${KESTREL_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${KESTREL_VERSION:-latest}"

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

case "$OS" in
  linux) OS_TAG="unknown-linux-gnu" ;;
  darwin) OS_TAG="apple-darwin" ;;
  *) echo "Unsupported OS: $OS" >&2; exit 1 ;;
esac

case "$ARCH" in
  x86_64|amd64) ARCH_TAG="x86_64" ;;
  aarch64|arm64) ARCH_TAG="aarch64" ;;
  *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

TARGET="${ARCH_TAG}-${OS_TAG}"
ARTIFACT="kestrel-${TARGET}.tar.gz"

if [ "$VERSION" = "latest" ]; then
  URL="https://github.com/${REPO}/releases/latest/download/${ARTIFACT}"
else
  URL="https://github.com/${REPO}/releases/download/${VERSION}/${ARTIFACT}"
fi

mkdir -p "$INSTALL_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Installing Kestrel (${TARGET}) to ${INSTALL_DIR}..."
if curl -fsSL "$URL" -o "${TMP_DIR}/${ARTIFACT}" 2>/dev/null; then
  tar -xzf "${TMP_DIR}/${ARTIFACT}" -C "$TMP_DIR"
  install -m 0755 "${TMP_DIR}/kestrel" "${INSTALL_DIR}/kestrel"
  echo "✓ Installed kestrel binary to ${INSTALL_DIR}/kestrel"
elif command -v cargo >/dev/null 2>&1; then
  echo "Prebuilt release asset not found for ${TARGET}; building from source via cargo..."
  cargo install --git "https://github.com/${REPO}.git" kestrel-cli
else
  echo "Could not download ${URL} and cargo is not installed." >&2
  echo "Install Rust (https://rustup.rs) or visit https://github.com/${REPO}/releases" >&2
  exit 1
fi

echo ""
echo "Next steps:"
echo "  1. Ensure ${INSTALL_DIR} is on your PATH"
echo "  2. pip install git+https://github.com/Rahulchaube1/Kestrel.git"
echo "  3. kestrel-rl preflight"
