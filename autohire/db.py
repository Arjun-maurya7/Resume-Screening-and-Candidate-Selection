"""SQLite persistence layer for AutoHire AI (9 normalized tables)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from autohire.schemas import (
    ApplicantRecord,
    CandidateDecisionInput,
    CandidateDecisionRecord,
    CandidateScorecard,
    DispatchResult,
    DraftApprovalStatus,
    EmailDraftRecord,
    EmailDraftSchema,
    EmailType,
    JDRubric,
    JDRubricRecord,
    RubricApprovalStatus,
    SkillEvidence,
    WorkflowStatus,
    utc_now_iso,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_applicant_id TEXT NOT NULL UNIQUE,
    full_name TEXT,
    email TEXT,
    phone TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_descriptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    raw_description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'ARCHIVED')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jd_rubrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    job_title TEXT NOT NULL,
    must_have_skills_json TEXT NOT NULL DEFAULT '[]',
    nice_to_have_skills_json TEXT NOT NULL DEFAULT '[]',
    min_years_experience REAL NOT NULL DEFAULT 0.0 CHECK (min_years_experience >= 0),
    required_qualifications_json TEXT NOT NULL DEFAULT '[]',
    evaluation_criteria_json TEXT NOT NULL DEFAULT '[]',
    approval_status TEXT NOT NULL DEFAULT 'DRAFT' CHECK (approval_status IN ('DRAFT', 'APPROVED', 'SUPERSEDED')),
    approved_by TEXT,
    approved_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (job_id, version),
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    job_id INTEGER,
    applied_role TEXT,
    source_type TEXT NOT NULL CHECK (source_type IN ('CSV', 'PDF_BULK', 'GOOGLE_SHEETS')),
    source_ref TEXT,
    resume_text TEXT NOT NULL,
    resume_sha256 TEXT NOT NULL,
    resume_metadata_json TEXT NOT NULL DEFAULT '{}',
    faiss_indexed INTEGER NOT NULL DEFAULT 0 CHECK (faiss_indexed IN (0, 1)),
    ingested_at TEXT NOT NULL,
    UNIQUE (candidate_id, resume_sha256),
    FOREIGN KEY (candidate_id) REFERENCES candidates(id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS screening_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    rubric_id INTEGER NOT NULL,
    rag_mode TEXT NOT NULL CHECK (rag_mode IN ('Generic RAG', 'RAG Fusion')),
    retrieval_rrf_score REAL,
    total_score REAL NOT NULL CHECK (total_score >= 0 AND total_score <= 100),
    skill_score REAL NOT NULL CHECK (skill_score >= 0 AND skill_score <= 50),
    experience_score REAL NOT NULL CHECK (experience_score >= 0 AND experience_score <= 25),
    project_score REAL NOT NULL CHECK (project_score >= 0 AND project_score <= 15),
    education_score REAL NOT NULL CHECK (education_score >= 0 AND education_score <= 10),
    matched_skills_json TEXT NOT NULL DEFAULT '[]',
    missing_skills_json TEXT NOT NULL DEFAULT '[]',
    supporting_evidence_json TEXT NOT NULL DEFAULT '[]',
    experience_assessment TEXT NOT NULL,
    project_relevance TEXT NOT NULL,
    education_assessment TEXT NOT NULL,
    evaluation_explanation TEXT NOT NULL,
    review_recommendation TEXT NOT NULL CHECK (
        review_recommendation IN ('STRONG_FIT', 'MODERATE_FIT', 'POTENTIAL_FIT', 'LOW_EVIDENCE_FIT')
    ),
    llm_model TEXT NOT NULL,
    screened_at TEXT NOT NULL,
    UNIQUE (application_id, rubric_id),
    FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE,
    FOREIGN KEY (rubric_id) REFERENCES jd_rubrics(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS candidate_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    previous_status TEXT NOT NULL DEFAULT 'PENDING_REVIEW' CHECK (
        previous_status IN ('PENDING_REVIEW', 'ACCEPTED', 'REJECTED', 'ON_HOLD')
    ),
    decision_status TEXT NOT NULL CHECK (decision_status IN ('ACCEPTED', 'REJECTED', 'ON_HOLD')),
    decided_by TEXT NOT NULL DEFAULT 'hr_recruiter',
    decision_reason TEXT,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    decided_at TEXT NOT NULL,
    FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_active_decision
    ON candidate_decisions(application_id, job_id)
    WHERE is_active = 1;

CREATE TABLE IF NOT EXISTS email_drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    decision_id INTEGER NOT NULL,
    email_type TEXT NOT NULL CHECK (email_type IN ('OFFER_NEXT_STEPS', 'REJECTION_FEEDBACK')),
    recipient_email TEXT NOT NULL,
    subject TEXT NOT NULL,
    body_text TEXT NOT NULL,
    is_edited INTEGER NOT NULL DEFAULT 0 CHECK (is_edited IN (0, 1)),
    approval_status TEXT NOT NULL DEFAULT 'DRAFT' CHECK (
        approval_status IN ('DRAFT', 'APPROVED', 'DISCARDED', 'SUPERSEDED')
    ),
    approved_by TEXT,
    approved_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE,
    FOREIGN KEY (decision_id) REFERENCES candidate_decisions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS email_dispatch_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    draft_id INTEGER NOT NULL,
    application_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    recipient_email TEXT NOT NULL,
    email_type TEXT NOT NULL CHECK (email_type IN ('OFFER_NEXT_STEPS', 'REJECTION_FEEDBACK')),
    delivery_mode TEXT NOT NULL CHECK (delivery_mode IN ('DRY_RUN', 'SMTP')),
    dispatch_status TEXT NOT NULL CHECK (
        dispatch_status IN ('SIMULATED_SENT', 'SIMULATED_FAILED', 'SENT', 'FAILED', 'BLOCKED_DUPLICATE')
    ),
    smtp_response TEXT,
    error_message TEXT,
    dispatched_by TEXT NOT NULL DEFAULT 'hr_recruiter',
    dispatched_at TEXT NOT NULL,
    FOREIGN KEY (draft_id) REFERENCES email_drafts(id) ON DELETE CASCADE,
    FOREIGN KEY (application_id) REFERENCES applications(id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_prevent_duplicate_smtp
    ON email_dispatch_logs(application_id, job_id, email_type)
    WHERE delivery_mode = 'SMTP' AND dispatch_status = 'SENT';

CREATE TABLE IF NOT EXISTS workflow_executions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL UNIQUE,
    job_id INTEGER,
    current_stage TEXT NOT NULL,
    workflow_status TEXT NOT NULL DEFAULT 'IN_PROGRESS' CHECK (
        workflow_status IN ('IN_PROGRESS', 'AWAITING_HUMAN', 'COMPLETED', 'FAILED')
    ),
    checkpoint_state_json TEXT NOT NULL DEFAULT '{}',
    error_details TEXT,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY (job_id) REFERENCES job_descriptions(id) ON DELETE SET NULL
);
"""


class AutoHireDatabase:
    """Transactional SQLite repository managing all AutoHire AI persistence."""

    def __init__(self, db_path: Path | str) -> None:
        self._is_memory = str(db_path).strip() == ":memory:"
        self.db_path = Path(":memory:") if self._is_memory else Path(db_path)
        self._memory_conn: sqlite3.Connection | None = None
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _configure_connection(self, conn: sqlite3.Connection) -> sqlite3.Connection:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection inside a transaction."""
        if self._is_memory:
            if self._memory_conn is None:
                self._memory_conn = self._configure_connection(sqlite3.connect(":memory:"))
            conn = self._memory_conn
            with conn:
                yield conn
            return

        conn = self._configure_connection(sqlite3.connect(self.db_path))
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def close(self) -> None:
        """Close any persistent in-memory SQLite connection."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def init_db(self) -> None:
        """Create all 9 tables and partial unique indexes if not present."""
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)

    def list_tables(self) -> list[str]:
        """Return sorted user table names excluding internal sqlite_* tables."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        return [row["name"] for row in rows]

    def list_indexes(self) -> list[str]:
        """Return sorted explicit index names."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        return [row["name"] for row in rows]

    def upsert_candidate_and_application(
        self,
        record: ApplicantRecord,
        job_id: int | None = None,
    ) -> tuple[int, int, bool]:
        """Insert or update candidate identity and deduplicate resume applications."""
        now = utc_now_iso()
        with self.connection() as conn:
            cand_row = conn.execute(
                "SELECT id, full_name, email, phone FROM candidates WHERE external_applicant_id = ?",
                (record.external_applicant_id,),
            ).fetchone()

            if cand_row is None:
                cursor = conn.execute(
                    """
                    INSERT INTO candidates (external_applicant_id, full_name, email, phone, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (record.external_applicant_id, record.full_name, record.email, record.phone, now, now),
                )
                candidate_id = int(cursor.lastrowid)
            else:
                candidate_id = int(cand_row["id"])
                new_name = record.full_name or cand_row["full_name"]
                new_email = record.email or cand_row["email"]
                new_phone = record.phone or cand_row["phone"]
                if (
                    new_name != cand_row["full_name"]
                    or new_email != cand_row["email"]
                    or new_phone != cand_row["phone"]
                ):
                    conn.execute(
                        "UPDATE candidates SET full_name = ?, email = ?, phone = ?, updated_at = ? WHERE id = ?",
                        (new_name, new_email, new_phone, now, candidate_id),
                    )

            existing_app = conn.execute(
                "SELECT id FROM applications WHERE candidate_id = ? AND resume_sha256 = ?",
                (candidate_id, record.resume_sha256),
            ).fetchone()

            if existing_app is not None:
                return candidate_id, int(existing_app["id"]), False

            app_cursor = conn.execute(
                """
                INSERT INTO applications (
                    candidate_id, job_id, applied_role, source_type, source_ref,
                    resume_text, resume_sha256, resume_metadata_json, faiss_indexed, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    candidate_id,
                    job_id,
                    record.applied_role,
                    record.source_type,
                    record.source_ref,
                    record.resume_text,
                    record.resume_sha256,
                    json.dumps(record.resume_metadata, ensure_ascii=False),
                    now,
                ),
            )
            return candidate_id, int(app_cursor.lastrowid), True

    def get_application(self, application_id: int) -> dict[str, Any] | None:
        """Fetch an application joined with its candidate profile."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT a.*, c.external_applicant_id, c.full_name, c.email, c.phone
                FROM applications a
                JOIN candidates c ON c.id = a.candidate_id
                WHERE a.id = ?
                """,
                (application_id,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["resume_metadata"] = json.loads(data.pop("resume_metadata_json"))
        return data

    def list_applications(self, job_id: int | None = None, only_unindexed: bool = False) -> list[dict[str, Any]]:
        """List ingested applications with candidate metadata."""
        clauses: list[str] = []
        params: list[Any] = []
        if job_id is not None:
            clauses.append("(a.job_id = ? OR a.job_id IS NULL)")
            params.append(job_id)
        if only_unindexed:
            clauses.append("a.faiss_indexed = 0")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT a.*, c.external_applicant_id, c.full_name, c.email, c.phone
                FROM applications a
                JOIN candidates c ON c.id = a.candidate_id
                {where_sql}
                ORDER BY a.id ASC
                """,
                params,
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["resume_metadata"] = json.loads(item.pop("resume_metadata_json"))
            results.append(item)
        return results

    def mark_applications_indexed(self, application_ids: list[int], indexed: bool = True) -> None:
        """Update `faiss_indexed` flag for a batch of applications."""
        if not application_ids:
            return
        placeholders = ",".join("?" for _ in application_ids)
        flag = 1 if indexed else 0
        with self.connection() as conn:
            conn.execute(
                f"UPDATE applications SET faiss_indexed = ? WHERE id IN ({placeholders})",
                [flag, *application_ids],
            )

    def clear_applications(self) -> int:
        """Delete all candidates and applications (cascades screening, decisions, and email logs)."""
        with self.connection() as conn:
            cursor = conn.execute("DELETE FROM applications")
            deleted = int(cursor.rowcount)
            conn.execute("DELETE FROM candidates")
        return deleted

    def create_job_description(self, title: str, raw_description: str) -> int:
        """Persist a new job description record and return its ID."""
        clean_title = title.strip()
        clean_desc = raw_description.strip()
        if not clean_title or not clean_desc:
            raise ValueError("Job title and raw_description must be non-empty")
        now = utc_now_iso()
        with self.connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO job_descriptions (title, raw_description, status, created_at, updated_at)
                VALUES (?, ?, 'ACTIVE', ?, ?)
                """,
                (clean_title, clean_desc, now, now),
            )
            return int(cursor.lastrowid)

    def get_job_description(self, job_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM job_descriptions WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_job_descriptions(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM job_descriptions ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _row_to_rubric(row: sqlite3.Row) -> JDRubricRecord:
        return JDRubricRecord(
            id=int(row["id"]),
            job_id=int(row["job_id"]),
            version=int(row["version"]),
            job_title=row["job_title"],
            must_have_skills=json.loads(row["must_have_skills_json"]),
            nice_to_have_skills=json.loads(row["nice_to_have_skills_json"]),
            min_years_experience=float(row["min_years_experience"]),
            required_qualifications=json.loads(row["required_qualifications_json"]),
            evaluation_criteria=json.loads(row["evaluation_criteria_json"]),
            approval_status=row["approval_status"],
            approved_by=row["approved_by"],
            approved_at=row["approved_at"],
            created_at=row["created_at"],
        )

    def save_jd_rubric(
        self,
        job_id: int,
        rubric: JDRubric,
        approval_status: RubricApprovalStatus = "DRAFT",
        approved_by: str | None = None,
    ) -> JDRubricRecord:
        """Persist a new versioned JD rubric for a job description."""
        now = utc_now_iso()
        approved_at = now if approval_status == "APPROVED" else None
        effective_approver = (approved_by or "hr_recruiter") if approval_status == "APPROVED" else None

        with self.connection() as conn:
            max_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM jd_rubrics WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            next_version = int(max_row["max_ver"]) + 1

            if approval_status == "APPROVED":
                conn.execute(
                    "UPDATE jd_rubrics SET approval_status = 'SUPERSEDED' WHERE job_id = ? AND approval_status = 'APPROVED'",
                    (job_id,),
                )

            cursor = conn.execute(
                """
                INSERT INTO jd_rubrics (
                    job_id, version, job_title, must_have_skills_json, nice_to_have_skills_json,
                    min_years_experience, required_qualifications_json, evaluation_criteria_json,
                    approval_status, approved_by, approved_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    next_version,
                    rubric.job_title,
                    json.dumps(rubric.must_have_skills, ensure_ascii=False),
                    json.dumps(rubric.nice_to_have_skills, ensure_ascii=False),
                    rubric.min_years_experience,
                    json.dumps(rubric.required_qualifications, ensure_ascii=False),
                    json.dumps(rubric.evaluation_criteria, ensure_ascii=False),
                    approval_status,
                    effective_approver,
                    approved_at,
                    now,
                ),
            )
            saved = conn.execute("SELECT * FROM jd_rubrics WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return self._row_to_rubric(saved)

    def approve_jd_rubric(
        self,
        rubric_id: int,
        edited_rubric: JDRubric | None = None,
        approved_by: str = "hr_recruiter",
    ) -> JDRubricRecord:
        """Apply optional HR edits and mark the target rubric APPROVED."""
        now = utc_now_iso()
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM jd_rubrics WHERE id = ?", (rubric_id,)).fetchone()
            if row is None:
                raise ValueError(f"Rubric {rubric_id} not found")
            job_id = int(row["job_id"])

            conn.execute(
                "UPDATE jd_rubrics SET approval_status = 'SUPERSEDED' WHERE job_id = ? AND approval_status = 'APPROVED' AND id != ?",
                (job_id, rubric_id),
            )

            if edited_rubric is not None:
                conn.execute(
                    """
                    UPDATE jd_rubrics
                    SET job_title = ?, must_have_skills_json = ?, nice_to_have_skills_json = ?,
                        min_years_experience = ?, required_qualifications_json = ?,
                        evaluation_criteria_json = ?, approval_status = 'APPROVED',
                        approved_by = ?, approved_at = ?
                    WHERE id = ?
                    """,
                    (
                        edited_rubric.job_title,
                        json.dumps(edited_rubric.must_have_skills, ensure_ascii=False),
                        json.dumps(edited_rubric.nice_to_have_skills, ensure_ascii=False),
                        edited_rubric.min_years_experience,
                        json.dumps(edited_rubric.required_qualifications, ensure_ascii=False),
                        json.dumps(edited_rubric.evaluation_criteria, ensure_ascii=False),
                        approved_by,
                        now,
                        rubric_id,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE jd_rubrics SET approval_status = 'APPROVED', approved_by = ?, approved_at = ? WHERE id = ?",
                    (approved_by, now, rubric_id),
                )
            updated = conn.execute("SELECT * FROM jd_rubrics WHERE id = ?", (rubric_id,)).fetchone()
        return self._row_to_rubric(updated)

    def get_jd_rubric(self, rubric_id: int) -> JDRubricRecord | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM jd_rubrics WHERE id = ?", (rubric_id,)).fetchone()
        return self._row_to_rubric(row) if row is not None else None

    def get_active_approved_rubric(self, job_id: int) -> JDRubricRecord | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM jd_rubrics WHERE job_id = ? AND approval_status = 'APPROVED' ORDER BY version DESC LIMIT 1",
                (job_id,),
            ).fetchone()
        return self._row_to_rubric(row) if row is not None else None

    def upsert_screening_result(self, scorecard: CandidateScorecard) -> int:
        """Insert or update screening scorecard keyed by (application_id, rubric_id)."""
        now = scorecard.screened_at or utc_now_iso()
        matched_json = json.dumps([item.model_dump() for item in scorecard.matched_skills], ensure_ascii=False)
        missing_json = json.dumps(scorecard.missing_skills, ensure_ascii=False)
        evidence_json = json.dumps(scorecard.supporting_evidence, ensure_ascii=False)

        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO screening_results (
                    application_id, job_id, rubric_id, rag_mode, retrieval_rrf_score,
                    total_score, skill_score, experience_score, project_score, education_score,
                    matched_skills_json, missing_skills_json, supporting_evidence_json,
                    experience_assessment, project_relevance, education_assessment,
                    evaluation_explanation, review_recommendation, llm_model, screened_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(application_id, rubric_id) DO UPDATE SET
                    rag_mode = excluded.rag_mode,
                    retrieval_rrf_score = excluded.retrieval_rrf_score,
                    total_score = excluded.total_score,
                    skill_score = excluded.skill_score,
                    experience_score = excluded.experience_score,
                    project_score = excluded.project_score,
                    education_score = excluded.education_score,
                    matched_skills_json = excluded.matched_skills_json,
                    missing_skills_json = excluded.missing_skills_json,
                    supporting_evidence_json = excluded.supporting_evidence_json,
                    experience_assessment = excluded.experience_assessment,
                    project_relevance = excluded.project_relevance,
                    education_assessment = excluded.education_assessment,
                    evaluation_explanation = excluded.evaluation_explanation,
                    review_recommendation = excluded.review_recommendation,
                    llm_model = excluded.llm_model,
                    screened_at = excluded.screened_at
                """,
                (
                    scorecard.application_id,
                    scorecard.job_id,
                    scorecard.rubric_id,
                    scorecard.rag_mode,
                    scorecard.retrieval_rrf_score,
                    scorecard.total_score,
                    scorecard.skill_score,
                    scorecard.experience_score,
                    scorecard.project_score,
                    scorecard.education_score,
                    matched_json,
                    missing_json,
                    evidence_json,
                    scorecard.experience_assessment,
                    scorecard.project_relevance,
                    scorecard.education_assessment,
                    scorecard.evaluation_explanation,
                    scorecard.review_recommendation,
                    scorecard.llm_model,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT id FROM screening_results WHERE application_id = ? AND rubric_id = ?",
                (scorecard.application_id, scorecard.rubric_id),
            ).fetchone()
        return int(row["id"])

    def get_leaderboard(self, job_id: int, rubric_id: int | None = None) -> list[dict[str, Any]]:
        """Return candidates ranked by deterministic score with active HR status."""
        clauses = ["sr.job_id = ?"]
        params: list[Any] = [job_id]
        if rubric_id is not None:
            clauses.append("sr.rubric_id = ?")
            params.append(rubric_id)
        where_sql = " AND ".join(clauses)

        with self.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    sr.*,
                    a.applied_role,
                    a.source_type,
                    a.resume_text,
                    c.external_applicant_id,
                    c.full_name,
                    c.email,
                    c.phone,
                    cd.id AS decision_id,
                    COALESCE(cd.decision_status, 'PENDING_REVIEW') AS hr_status,
                    cd.decision_reason,
                    cd.decided_by,
                    cd.decided_at
                FROM screening_results sr
                JOIN applications a ON a.id = sr.application_id
                JOIN candidates c ON c.id = a.candidate_id
                LEFT JOIN candidate_decisions cd
                    ON cd.application_id = sr.application_id
                    AND cd.job_id = sr.job_id
                    AND cd.is_active = 1
                WHERE {where_sql}
                ORDER BY sr.total_score DESC, sr.application_id ASC
                """,
                params,
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["matched_skills"] = [
                SkillEvidence(**entry) for entry in json.loads(item.pop("matched_skills_json"))
            ]
            item["missing_skills"] = json.loads(item.pop("missing_skills_json"))
            item["supporting_evidence"] = json.loads(item.pop("supporting_evidence_json"))
            results.append(item)
        return results

    def record_decision(self, decision: CandidateDecisionInput) -> CandidateDecisionRecord:
        """Persist an auditable HR status change and supersede stale drafts if status changed."""
        now = utc_now_iso()
        with self.connection() as conn:
            prev_row = conn.execute(
                """
                SELECT id, decision_status
                FROM candidate_decisions
                WHERE application_id = ? AND job_id = ? AND is_active = 1
                """,
                (decision.application_id, decision.job_id),
            ).fetchone()

            previous_status = prev_row["decision_status"] if prev_row is not None else "PENDING_REVIEW"
            if prev_row is not None:
                conn.execute(
                    "UPDATE candidate_decisions SET is_active = 0 WHERE id = ?",
                    (prev_row["id"],),
                )

            cursor = conn.execute(
                """
                INSERT INTO candidate_decisions (
                    application_id, job_id, previous_status, decision_status,
                    decided_by, decision_reason, is_active, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    decision.application_id,
                    decision.job_id,
                    previous_status,
                    decision.decision_status,
                    decision.decided_by,
                    decision.decision_reason,
                    now,
                ),
            )

            if decision.decision_status != previous_status:
                conn.execute(
                    """
                    UPDATE email_drafts
                    SET approval_status = 'SUPERSEDED', updated_at = ?
                    WHERE application_id = ? AND job_id = ? AND approval_status IN ('DRAFT', 'APPROVED')
                    """,
                    (now, decision.application_id, decision.job_id),
                )

            saved = conn.execute(
                "SELECT * FROM candidate_decisions WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()

        return CandidateDecisionRecord(
            id=int(saved["id"]),
            application_id=int(saved["application_id"]),
            job_id=int(saved["job_id"]),
            previous_status=saved["previous_status"],
            decision_status=saved["decision_status"],
            decided_by=saved["decided_by"],
            decision_reason=saved["decision_reason"],
            is_active=bool(saved["is_active"]),
            decided_at=saved["decided_at"],
        )

    def get_active_decision(self, application_id: int, job_id: int) -> CandidateDecisionRecord | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM candidate_decisions WHERE application_id = ? AND job_id = ? AND is_active = 1",
                (application_id, job_id),
            ).fetchone()
        if row is None:
            return None
        return CandidateDecisionRecord(
            id=int(row["id"]),
            application_id=int(row["application_id"]),
            job_id=int(row["job_id"]),
            previous_status=row["previous_status"],
            decision_status=row["decision_status"],
            decided_by=row["decided_by"],
            decision_reason=row["decision_reason"],
            is_active=bool(row["is_active"]),
            decided_at=row["decided_at"],
        )

    def list_decision_history(
        self,
        job_id: int | None = None,
        application_id: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if job_id is not None:
            clauses.append("cd.job_id = ?")
            params.append(job_id)
        if application_id is not None:
            clauses.append("cd.application_id = ?")
            params.append(application_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT cd.*, c.external_applicant_id, c.full_name, c.email
                FROM candidate_decisions cd
                JOIN applications a ON a.id = cd.application_id
                JOIN candidates c ON c.id = a.candidate_id
                {where_sql}
                ORDER BY cd.id DESC
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _row_to_draft(row: sqlite3.Row) -> EmailDraftRecord:
        return EmailDraftRecord(
            id=int(row["id"]),
            application_id=int(row["application_id"]),
            job_id=int(row["job_id"]),
            decision_id=int(row["decision_id"]),
            email_type=row["email_type"],
            recipient_email=row["recipient_email"],
            subject=row["subject"],
            body_text=row["body_text"],
            is_edited=bool(row["is_edited"]),
            approval_status=row["approval_status"],
            approved_by=row["approved_by"],
            approved_at=row["approved_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_email_draft(
        self,
        application_id: int,
        job_id: int,
        decision_id: int,
        recipient_email: str,
        draft: EmailDraftSchema,
    ) -> EmailDraftRecord:
        """Persist an Agent 3 draft after enforcing non-ON_HOLD eligibility."""
        now = utc_now_iso()
        with self.connection() as conn:
            dec_row = conn.execute(
                """
                SELECT id, decision_status, is_active
                FROM candidate_decisions
                WHERE id = ? AND application_id = ? AND job_id = ?
                """,
                (decision_id, application_id, job_id),
            ).fetchone()
            if dec_row is None:
                raise ValueError(f"Decision {decision_id} not found for application {application_id}, job {job_id}")
            if int(dec_row["is_active"]) != 1:
                raise ValueError("Cannot create draft for a superseded decision")
            status = dec_row["decision_status"]
            if status not in ("ACCEPTED", "REJECTED"):
                raise ValueError(f"Candidates with status '{status}' cannot receive offer or rejection drafts")

            expected_type: EmailType = "OFFER_NEXT_STEPS" if status == "ACCEPTED" else "REJECTION_FEEDBACK"
            if draft.email_type != expected_type:
                raise ValueError(f"Decision '{status}' requires email_type '{expected_type}', got '{draft.email_type}'")

            conn.execute(
                """
                UPDATE email_drafts
                SET approval_status = 'SUPERSEDED', updated_at = ?
                WHERE application_id = ? AND job_id = ? AND approval_status = 'DRAFT'
                """,
                (now, application_id, job_id),
            )

            cursor = conn.execute(
                """
                INSERT INTO email_drafts (
                    application_id, job_id, decision_id, email_type, recipient_email,
                    subject, body_text, is_edited, approval_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 'DRAFT', ?, ?)
                """,
                (
                    application_id,
                    job_id,
                    decision_id,
                    draft.email_type,
                    recipient_email.strip().lower(),
                    draft.subject.strip(),
                    draft.body_text.strip(),
                    now,
                    now,
                ),
            )
            saved = conn.execute("SELECT * FROM email_drafts WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return self._row_to_draft(saved)

    def update_email_draft(
        self,
        draft_id: int,
        subject: str,
        body_text: str,
        approval_status: DraftApprovalStatus | None = None,
        approved_by: str | None = None,
    ) -> EmailDraftRecord:
        """Update subject/body edits and optionally transition draft approval state."""
        now = utc_now_iso()
        clean_subject = subject.strip()
        clean_body = body_text.strip()
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM email_drafts WHERE id = ?", (draft_id,)).fetchone()
            if row is None:
                raise ValueError(f"Email draft {draft_id} not found")

            edited = 1 if (row["is_edited"] == 1 or clean_subject != row["subject"] or clean_body != row["body_text"]) else 0
            next_status = approval_status or row["approval_status"]
            next_approved_by = row["approved_by"]
            next_approved_at = row["approved_at"]
            if next_status == "APPROVED":
                next_approved_by = approved_by or "hr_recruiter"
                next_approved_at = now

            conn.execute(
                """
                UPDATE email_drafts
                SET subject = ?, body_text = ?, is_edited = ?, approval_status = ?,
                    approved_by = ?, approved_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_subject, clean_body, edited, next_status, next_approved_by, next_approved_at, now, draft_id),
            )
            updated = conn.execute("SELECT * FROM email_drafts WHERE id = ?", (draft_id,)).fetchone()
        return self._row_to_draft(updated)

    def get_email_draft(self, draft_id: int) -> EmailDraftRecord | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM email_drafts WHERE id = ?", (draft_id,)).fetchone()
        return self._row_to_draft(row) if row is not None else None

    def list_email_drafts(self, job_id: int, approval_status: str | None = None) -> list[dict[str, Any]]:
        clauses = ["ed.job_id = ?"]
        params: list[Any] = [job_id]
        if approval_status is not None:
            clauses.append("ed.approval_status = ?")
            params.append(approval_status)
        where_sql = " AND ".join(clauses)

        with self.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT ed.*, c.external_applicant_id, c.full_name, cd.decision_status AS current_hr_status
                FROM email_drafts ed
                JOIN applications a ON a.id = ed.application_id
                JOIN candidates c ON c.id = a.candidate_id
                LEFT JOIN candidate_decisions cd
                    ON cd.application_id = ed.application_id
                    AND cd.job_id = ed.job_id
                    AND cd.is_active = 1
                WHERE {where_sql}
                ORDER BY ed.id DESC
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def has_sent_smtp_email(self, application_id: int, job_id: int, email_type: EmailType) -> bool:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM email_dispatch_logs
                WHERE application_id = ? AND job_id = ? AND email_type = ?
                  AND delivery_mode = 'SMTP' AND dispatch_status = 'SENT'
                LIMIT 1
                """,
                (application_id, job_id, email_type),
            ).fetchone()
        return row is not None

    def log_email_dispatch(self, result: DispatchResult) -> int:
        with self.connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO email_dispatch_logs (
                    draft_id, application_id, job_id, recipient_email, email_type,
                    delivery_mode, dispatch_status, smtp_response, error_message,
                    dispatched_by, dispatched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.draft_id,
                    result.application_id,
                    result.job_id,
                    result.recipient_email,
                    result.email_type,
                    result.delivery_mode,
                    result.dispatch_status,
                    result.smtp_response,
                    result.error_message,
                    result.dispatched_by,
                    result.dispatched_at,
                ),
            )
            return int(cursor.lastrowid)

    def list_dispatch_logs(
        self,
        job_id: int | None = None,
        delivery_mode: str | None = None,
        dispatch_status: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if job_id is not None:
            clauses.append("l.job_id = ?")
            params.append(job_id)
        if delivery_mode is not None:
            clauses.append("l.delivery_mode = ?")
            params.append(delivery_mode)
        if dispatch_status is not None:
            clauses.append("l.dispatch_status = ?")
            params.append(dispatch_status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    l.*,
                    c.external_applicant_id,
                    c.full_name,
                    jd.title AS job_title
                FROM email_dispatch_logs l
                JOIN applications a ON a.id = l.application_id
                JOIN candidates c ON c.id = a.candidate_id
                JOIN job_descriptions jd ON jd.id = l.job_id
                {where_sql}
                ORDER BY l.id DESC
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def upsert_workflow_execution(
        self,
        thread_id: str,
        current_stage: str,
        workflow_status: WorkflowStatus = "IN_PROGRESS",
        checkpoint_state: dict[str, Any] | None = None,
        job_id: int | None = None,
        error_details: str | None = None,
    ) -> int:
        now = utc_now_iso()
        completed_at = now if workflow_status == "COMPLETED" else None
        payload = json.dumps(checkpoint_state or {}, ensure_ascii=False)

        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO workflow_executions (
                    thread_id, job_id, current_stage, workflow_status,
                    checkpoint_state_json, error_details, started_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    job_id = COALESCE(excluded.job_id, workflow_executions.job_id),
                    current_stage = excluded.current_stage,
                    workflow_status = excluded.workflow_status,
                    checkpoint_state_json = excluded.checkpoint_state_json,
                    error_details = excluded.error_details,
                    updated_at = excluded.updated_at,
                    completed_at = COALESCE(excluded.completed_at, workflow_executions.completed_at)
                """,
                (thread_id, job_id, current_stage, workflow_status, payload, error_details, now, now, completed_at),
            )
            row = conn.execute("SELECT id FROM workflow_executions WHERE thread_id = ?", (thread_id,)).fetchone()
        return int(row["id"])

    def get_workflow_execution(self, thread_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM workflow_executions WHERE thread_id = ?", (thread_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["checkpoint_state"] = json.loads(item.pop("checkpoint_state_json"))
        return item
