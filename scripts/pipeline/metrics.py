from __future__ import annotations

import json
from pathlib import Path

from .utils import (
    StateStore,
    build_step_logger,
    ensure_directory_layout,
    load_project_config,
    resolve_paths,
)

try:
    import duckdb
except ModuleNotFoundError:  # pragma: no cover
    duckdb = None


def _escape_copy_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def _write_empty_metrics(path: Path) -> None:
    if duckdb is None:
        raise ModuleNotFoundError("duckdb is required. Install dependencies with: pip install -r requirements.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect()
    try:
        conn.execute(
            f"""
            COPY (
                SELECT
                    CAST(NULL AS VARCHAR) AS metric_scope,
                    CAST(NULL AS VARCHAR) AS video_id,
                    CAST(NULL AS VARCHAR) AS interview_type,
                    CAST(NULL AS VARCHAR) AS interviewee_name,
                    CAST(NULL AS DATE) AS interview_date,
                    CAST(NULL AS VARCHAR) AS transcript_source,
                    CAST(NULL AS VARCHAR) AS workflow_name,
                    CAST(NULL AS BIGINT) AS answer_count,
                    CAST(NULL AS BIGINT) AS total_words,
                    CAST(NULL AS DOUBLE) AS avg_answer_len_words,
                    CAST(NULL AS DOUBLE) AS unique_ratio_avg,
                    CAST(NULL AS DOUBLE) AS speaking_rate_wps,
                    CAST(NULL AS BIGINT) AS longest_answer_len_words
                WHERE FALSE
            ) TO '{_escape_copy_path(path)}' (FORMAT PARQUET)
            """
        )
    finally:
        conn.close()


def run(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("metrics", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("metrics")

    try:
        if duckdb is None:
            raise ModuleNotFoundError("duckdb is required. Install dependencies with: pip install -r requirements.txt")

        pipeline = config.get("pipeline", {})
        workflow_name = str(pipeline.get("workflow_name", "default"))
        metrics_min_valid_pairs_when_review = int(pipeline.get("metrics_min_valid_pairs_when_review", 2))
        answers_path = paths.processed_answers
        if not answers_path.exists():
            _write_empty_metrics(paths.processed_metrics)
            details = {
                "answers_present": False,
                "metrics_rows": 0,
                "workflow_name": workflow_name,
                "metrics_parquet": str(paths.processed_metrics),
                "metrics_min_valid_pairs_when_review": metrics_min_valid_pairs_when_review,
            }
            state.finish_step(run_id, "success", details)
            logger.info("metrics complete: %s", json.dumps(details, sort_keys=True))
            print(json.dumps(details, indent=2, sort_keys=True))
            return 0

        conn = duckdb.connect(str(paths.state_db))
        try:
            conn.execute(
                """
                CREATE OR REPLACE TEMP TABLE answers AS
                SELECT * FROM read_parquet(?)
                """,
                [str(answers_path)],
            )
            answer_columns = {row[0] for row in conn.execute("DESCRIBE answers").fetchall()}
            if "workflow_name" not in answer_columns:
                conn.execute("ALTER TABLE answers ADD COLUMN workflow_name VARCHAR")
                conn.execute("UPDATE answers SET workflow_name = 'default'")
                answer_columns.add("workflow_name")
            if "pair_is_valid" in answer_columns:
                conn.execute(
                    """
                    CREATE OR REPLACE TEMP TABLE valid_pair_counts AS
                    SELECT
                        video_id,
                        SUM(CASE WHEN COALESCE(pair_is_valid, TRUE) THEN 1 ELSE 0 END) AS valid_pairs
                    FROM answers
                    GROUP BY video_id
                    """
                )
            else:
                conn.execute(
                    """
                    CREATE OR REPLACE TEMP TABLE valid_pair_counts AS
                    SELECT
                        video_id,
                        COUNT(*) AS valid_pairs
                    FROM answers
                    GROUP BY video_id
                    """
                )
            pair_valid_filter = "AND COALESCE(a.pair_is_valid, TRUE) = TRUE" if "pair_is_valid" in answer_columns else ""
            conn.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE eligible_answers AS
                SELECT a.*
                FROM answers a
                JOIN segment_state s ON a.video_id = s.video_id
                LEFT JOIN valid_pair_counts v ON a.video_id = v.video_id
                WHERE s.status = 'success'
                  AND (
                        COALESCE(s.needs_review, FALSE) = FALSE
                        OR COALESCE(v.valid_pairs, 0) >= {metrics_min_valid_pairs_when_review}
                  )
                  {pair_valid_filter}
                """
            )

            conn.execute(
                """
                CREATE OR REPLACE TEMP TABLE metrics AS
                WITH base AS (
                    SELECT
                        video_id,
                        interview_type,
                        interviewee_name,
                        interview_date,
                        transcript_source,
                        workflow_name,
                        word_count,
                        unique_ratio,
                        speaking_rate_wps
                    FROM eligible_answers
                ),
                by_video AS (
                    SELECT
                        'video' AS metric_scope,
                        video_id,
                        interview_type,
                        interviewee_name,
                        interview_date,
                        transcript_source,
                        workflow_name,
                        COUNT(*) AS answer_count,
                        SUM(word_count)::BIGINT AS total_words,
                        AVG(word_count)::DOUBLE AS avg_answer_len_words,
                        AVG(unique_ratio)::DOUBLE AS unique_ratio_avg,
                        AVG(speaking_rate_wps)::DOUBLE AS speaking_rate_wps,
                        MAX(word_count)::BIGINT AS longest_answer_len_words
                    FROM base
                    GROUP BY
                        video_id,
                        interview_type,
                        interviewee_name,
                        interview_date,
                        transcript_source,
                        workflow_name
                ),
                by_interviewee AS (
                    SELECT
                        'interviewee' AS metric_scope,
                        '*ALL*' AS video_id,
                        interview_type,
                        interviewee_name,
                        NULL::DATE AS interview_date,
                        transcript_source,
                        workflow_name,
                        COUNT(*) AS answer_count,
                        SUM(word_count)::BIGINT AS total_words,
                        AVG(word_count)::DOUBLE AS avg_answer_len_words,
                        AVG(unique_ratio)::DOUBLE AS unique_ratio_avg,
                        AVG(speaking_rate_wps)::DOUBLE AS speaking_rate_wps,
                        MAX(word_count)::BIGINT AS longest_answer_len_words
                    FROM base
                    GROUP BY
                        interview_type,
                        interviewee_name,
                        transcript_source,
                        workflow_name
                )
                SELECT * FROM by_video
                UNION ALL
                SELECT * FROM by_interviewee
                """
            )

            paths.processed_metrics.parent.mkdir(parents=True, exist_ok=True)
            conn.execute(
                f"COPY metrics TO '{_escape_copy_path(paths.processed_metrics)}' (FORMAT PARQUET)"
            )
            metrics_rows = int(conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0])
        finally:
            conn.close()

        details = {
            "answers_present": True,
            "metrics_rows": metrics_rows,
            "workflow_name": workflow_name,
            "metrics_parquet": str(paths.processed_metrics),
            "metrics_min_valid_pairs_when_review": metrics_min_valid_pairs_when_review,
        }
        state.finish_step(run_id, "success", details)
        logger.info("metrics complete: %s", json.dumps(details, sort_keys=True))
        print(json.dumps(details, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # pragma: no cover
        state.finish_step(run_id, "failed", {"error": str(exc)})
        logger.exception("metrics failed")
        return 1
    finally:
        state.close()
