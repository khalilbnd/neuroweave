# NeuroWeave Research Studio

**Phase 5, not started.** Only the TypeScript toolchain exists so far (strict `tsconfig`,
`npm run typecheck` in CI).

Planned screens: Experiment Lab, Network Observatory, Learning Analytics, Benchmark
Explorer. The studio will communicate with the Python engine exclusively through a
documented local API (FastAPI + WebSockets). The engine never depends on the studio.

```bash
npm ci
npm run typecheck
```
