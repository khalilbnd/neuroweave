#!/usr/bin/env bash
# Run every local quality gate that CI runs (except the multi-OS matrix).
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$root/engine"
uv sync --locked
uv run ruff format --check . ../examples
uv run ruff check . ../examples
uv run mypy
uv run pytest

if uv run --group docs python -c "import mkdocs" 2>/dev/null; then
  uv run --group docs mkdocs build --strict -f ../mkdocs.yml -d "$root/site"
fi

cd "$root/studio"
npm ci --silent
npm run typecheck
echo "All checks passed."
