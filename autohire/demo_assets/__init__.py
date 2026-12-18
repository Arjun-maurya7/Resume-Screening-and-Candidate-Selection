"""Synthetic demo dataset and deterministic offline mock LLMs for AutoHire AI."""

from autohire.demo_assets.offline_mocks import (
    DEMO_ASSETS_DIR,
    PYTHON_BACKEND_JD_PATH,
    SYNTHETIC_CSV_PATH,
    OfflineMockCommunicatorLLM,
    OfflineMockFusionLLM,
    OfflineMockRubricLLM,
    OfflineMockScreenerLLM,
    load_python_backend_jd,
    load_synthetic_csv_bytes,
    make_offline_screener_for_rubric,
)

__all__ = [
    "DEMO_ASSETS_DIR",
    "PYTHON_BACKEND_JD_PATH",
    "SYNTHETIC_CSV_PATH",
    "OfflineMockCommunicatorLLM",
    "OfflineMockFusionLLM",
    "OfflineMockRubricLLM",
    "OfflineMockScreenerLLM",
    "load_python_backend_jd",
    "load_synthetic_csv_bytes",
    "make_offline_screener_for_rubric",
]
