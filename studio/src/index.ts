/**
 * NeuroWeave Research Studio entry point.
 *
 * The studio is planned for Phase 5 and is not implemented. It will talk to the Python
 * engine only through the documented local API (FastAPI + WebSockets), so the engine
 * stays usable without it. This module exists so the TypeScript toolchain and CI are in
 * place from the start.
 */
export const STUDIO_STATUS = "planned" as const;

export type StudioStatus = typeof STUDIO_STATUS;
