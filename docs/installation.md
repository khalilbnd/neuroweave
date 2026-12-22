# Installation

NeuroWeave needs **Python 3.11 or newer**. The engine runs on the CPU and needs no GPU.

## With uv (recommended, reproducible)

[uv](https://docs.astral.sh/uv/) installs the exact dependency versions recorded in
`engine/uv.lock`:

```bash
git clone https://github.com/khalilbnd/neuroweave.git
cd neuroweave/engine
uv sync                 # creates engine/.venv with the engine and dev tools
uv run pytest           # verify the installation
```

Add `--group docs` to also install the documentation toolchain (Python 3.12 or newer).

## With pip

```bash
cd neuroweave/engine
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[datasets]"       # engine plus scikit-learn for dataset loading
pip install --group dev            # pinned dev tools (pip >= 25.1)
```

The engine itself depends only on NumPy. The `datasets` extra adds scikit-learn, which
the examples use to load Digits.

## Studio (TypeScript)

The studio is not implemented yet. To check its toolchain you need Node.js 22 or newer:

```bash
cd studio
npm ci
npm run typecheck
```
