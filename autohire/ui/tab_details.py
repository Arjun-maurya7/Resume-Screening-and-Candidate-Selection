"""Secondary view combining Detailed Candidate Scorecards, Manual Draft Editor, and Pipeline Audit."""

from __future__ import annotations

import streamlit as st

from autohire.config import AppConfig
from autohire.db import AutoHireDatabase
from autohire.ui import tab_communication, tab_leaderboard, tab_overview


def render(db: AutoHireDatabase, config: AppConfig) -> None:
    """Render detailed inspection tabs for interviewers or HR reviewers."""
    tab_scores, tab_comm, tab_ov = st.tabs(
        [
            "Candidate Scorecards & Evidence",
            "Draft Editor & Delivery Audit",
            "Pipeline Overview",
        ]
    )
    with tab_scores:
        tab_leaderboard.render(db, config)
    with tab_comm:
        tab_communication.render(db, config)
    with tab_ov:
        tab_overview.render(db, config)
