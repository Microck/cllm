#!/usr/bin/env sh
# cllm one-line installer (Linux / macOS):
#   curl -fsSL https://raw.githubusercontent.com/Microck/cllm/main/install.sh | sh
# Installs uv if needed (it brings its own Python), then cllm as an isolated tool: `cllm` and `claude-cllm`.
# Run from a checkout (./install.sh) it installs that checkout instead. Never launches a Kaggle GPU.
# Already have Python? `pipx install cllm-gateway` or `uv tool install cllm-gateway` does the same.
set -eu

say() { printf '%s\n' "$*"; }

if ! command -v uv >/dev/null 2>&1; then
  say "cllm: installing uv (https://docs.astral.sh/uv/) ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # make uv usable in this shell
  for d in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
    [ -x "$d/uv" ] && PATH="$d:$PATH" && export PATH
  done
fi

HERE=""
if [ -n "${0:-}" ] && [ -f "$0" ]; then
  HERE="$(cd "$(dirname "$0")" && pwd)"
fi

if [ -n "$HERE" ] && [ -f "$HERE/pyproject.toml" ] && grep -q '^name = "cllm-gateway"' "$HERE/pyproject.toml"; then
  say "cllm: installing from this checkout: $HERE"
  uv tool install --force --editable "$HERE"
else
  SRC="${CLLM_SOURCE:-cllm-gateway}"
  say "cllm: installing $SRC ..."
  uv tool install --force "$SRC" || uv tool install --force "git+https://github.com/Microck/cllm"
fi
[ -n "${CLLM_NO_MODIFY_PATH:-}" ] || uv tool update-shell >/dev/null 2>&1 || true

# desktop icon (click: start cllm and open the panel); skipped on headless machines or with CLLM_NO_SHORTCUT=1
CLLM_BIN="$(uv tool dir --bin 2>/dev/null)/cllm"
[ -x "$CLLM_BIN" ] || CLLM_BIN="$(command -v cllm || true)"
if [ -z "${CLLM_NO_SHORTCUT:-}" ] && [ -n "$CLLM_BIN" ] && { [ "$(uname)" = Darwin ] || [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; }; then
  "$CLLM_BIN" shortcut >/dev/null 2>&1 && ICON=1 || ICON=
fi

cat <<'EOF'

cllm is installed.
EOF
if [ -n "${ICON:-}" ]; then
  echo "Click the cllm icon (desktop or app menu) to start cllm and open the panel."
fi
cat <<'EOF'
Or, in a new terminal:

  cllm             # starts cllm and opens the panel; paste your Kaggle token there on the first run
  claude-cllm      # Claude Code on it
  cllm update      # upgrade when a new version is out
EOF
