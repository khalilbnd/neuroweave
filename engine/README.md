# neuroweave (engine)

The NeuroWeave numerical engine is a NumPy-only neural network library with manual
backpropagation, written for research on adaptive sparse connectivity.

See the [repository README](../README.md) for the full project description.

```bash
cd engine
uv sync                 # create .venv with the locked dev dependencies
uv run pytest           # run the test suite
uv run ruff check .     # lint
uv run mypy             # type-check (strict)
```

The engine has no dependency on the TypeScript studio or on any ML framework.
