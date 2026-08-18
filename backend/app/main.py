"""Wend API entrypoint.

Currently implemented: Phase 0 (scaffolding + toolchain). No recommendation
algorithm is live yet; see docs/DECISIONS.md for the phase log.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings

# Bumped as each phase lands, and asserted by tests, so the running service can
# never be ambiguous about which algorithm phase it implements (spec Section 6).
CURRENT_PHASE = 0

app = FastAPI(
    title="Wend API",
    description="Cross-domain, mood-aware personal taste dashboard.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,  # required for the per-device identity cookie
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "phase": CURRENT_PHASE,
        "env": get_settings().wend_env,
    }
