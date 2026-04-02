from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

from .utils import (
    StateStore,
    build_step_logger,
    ensure_directory_layout,
    filter_selected_videos,
    load_project_config,
    normalize_whitespace,
    parse_bool,
    resolve_paths,
    selected_video_ids,
    utc_now_iso,
    write_json,
)

try:
    import duckdb
except ModuleNotFoundError:  # pragma: no cover
    duckdb = None

STEP_TO_SCRIPT = {
    "manifest": "scripts/pipeline/manifest.py",
    "captions": "scripts/pipeline/captions.py",
    "download_audio": "scripts/pipeline/download_audio.py",
    "transcribe": "scripts/pipeline/transcribe.py",
    "diarize": "scripts/pipeline/diarize.py",
    "normalize": "scripts/pipeline/normalize.py",
    "segment": "scripts/pipeline/segment.py",
    "metrics": "scripts/pipeline/metrics.py",
    "export": "scripts/pipeline/export.py",
    "report": "scripts/pipeline/report.py",
}


def _escape_copy_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def _truncate(text: str, limit: int = 240) -> str:
    cleaned = normalize_whitespace(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def _fetch_one(cursor, default: dict[str, Any]) -> dict[str, Any]:
    row = cursor.fetchone()
    if row is None:
        return default
    columns = [col[0] for col in cursor.description]
    return dict(zip(columns, row))


def _format_outliers(rows: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        output.append({field: row.get(field) for field in fields})
    return output


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_None_\n"
    header = "| " + " | ".join(columns) + " |\n"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |\n"
    body_lines = []
    for row in rows:
        body_lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return header + sep + "\n".join(body_lines) + "\n"


def _to_iso(value: Any) -> str:
    if isinstance(value, dt.datetime):
        return value.isoformat(timespec="seconds")
    raw = _detail_text(value)
    if not raw:
        return ""
    try:
        return dt.datetime.fromisoformat(raw).isoformat(timespec="seconds")
    except ValueError:
        return raw


def _to_datetime(value: Any) -> dt.datetime | None:
    if isinstance(value, dt.datetime):
        return value
    raw = _detail_text(value)
    if not raw:
        return None
    try:
        return dt.datetime.fromisoformat(raw)
    except ValueError:
        return None


def _parse_details_json(raw_value: Any) -> dict[str, Any]:
    if isinstance(raw_value, dict):
        return raw_value
    text = normalize_whitespace(str(raw_value))
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except Exception:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return parsed


def _duration_seconds(started_at: Any, finished_at: Any) -> float | None:
    start = _to_datetime(started_at)
    finish = _to_datetime(finished_at)
    if start is None or finish is None:
        return None
    # Normalize tz-aware and naive timestamps before subtraction.
    if start.tzinfo is None and finish.tzinfo is not None:
        start = start.replace(tzinfo=finish.tzinfo)
    if start.tzinfo is not None and finish.tzinfo is None:
        finish = finish.replace(tzinfo=start.tzinfo)
    return round(max(0.0, (finish - start).total_seconds()), 3)


def _step_items_processed(details: dict[str, Any]) -> int | None:
    candidates = [
        "n_items_processed",
        "videos_total",
        "selected_videos_total",
        "answers_rows",
        "metrics_rows",
    ]
    for key in candidates:
        value = details.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return int(value)
        text = normalize_whitespace(str(value))
        if text.isdigit():
            return int(text)
    return None


def _detail_text(value: Any) -> str:
    if value is None:
        return ""
    cleaned = normalize_whitespace(str(value))
    if cleaned.lower() in {"none", "null"}:
        return ""
    return cleaned


def _step_reason(details: dict[str, Any], *, status: str) -> str:
    for key in ("reason", "message", "error"):
        value = _detail_text(details.get(key))
        if value:
            return _truncate(value, 180)
    if status == "skipped":
        return "idempotent skip"
    return ""


def _resolve_report_dir(paths, report_dir_value: str) -> Path:
    if not report_dir_value:
        return paths.exports_report_json.parent
    report_dir = Path(report_dir_value).expanduser()
    if not report_dir.is_absolute():
        report_dir = (paths.repo_root / report_dir).resolve()
    return report_dir


def _select_context_id(conn, workflow_name: str, active_context_id: str) -> str:
    if active_context_id:
        return active_context_id

    cursor = conn.execute(
        """
        SELECT
            context_id,
            MAX(started_at) AS last_started_at,
            COUNT(*) AS step_count,
            SUM(CASE WHEN step_name <> 'report' THEN 1 ELSE 0 END) AS non_report_steps,
            SUM(
                CASE
                    WHEN json_extract_string(details_json, '$.workflow_name') = ? THEN 1
                    ELSE 0
                END
            ) AS workflow_match_count
        FROM step_runs
        WHERE context_id IS NOT NULL AND context_id <> ''
        GROUP BY context_id
        ORDER BY workflow_match_count DESC, non_report_steps DESC, step_count DESC, last_started_at DESC
        """,
        [workflow_name],
    )
    rows = [dict(zip([col[0] for col in cursor.description], row)) for row in cursor.fetchall()]
    if not rows:
        return ""

    for row in rows:
        if int(row.get("workflow_match_count") or 0) > 0 and int(row.get("non_report_steps") or 0) > 0:
            return normalize_whitespace(str(row.get("context_id")))
    for row in rows:
        if int(row.get("workflow_match_count") or 0) > 0:
            return normalize_whitespace(str(row.get("context_id")))
    return normalize_whitespace(str(rows[0].get("context_id")))


def _latest_step_rows_for_workflow(conn, workflow_name: str) -> list[dict[str, Any]]:
    cursor = conn.execute(
        """
        SELECT
            run_id,
            context_id,
            step_name,
            started_at,
            finished_at,
            status,
            details_json
        FROM (
            SELECT
                run_id,
                context_id,
                step_name,
                started_at,
                finished_at,
                status,
                details_json,
                ROW_NUMBER() OVER (PARTITION BY step_name ORDER BY started_at DESC) AS row_num
            FROM step_runs
            WHERE json_extract_string(details_json, '$.workflow_name') = ?
        )
        WHERE row_num = 1
        ORDER BY started_at
        """,
        [workflow_name],
    )
    rows = cursor.fetchall()
    columns = [col[0] for col in cursor.description]
    return [dict(zip(columns, row)) for row in rows]


def run(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("report", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("report")

    try:
        if duckdb is None:
            raise ModuleNotFoundError("duckdb is required. Install dependencies with: pip install -r requirements.txt")

        pipeline = config.get("pipeline", {})
        workflow_name = normalize_whitespace(str(pipeline.get("workflow_name", "default"))) or "default"
        transcript_mode = normalize_whitespace(str(pipeline.get("transcript_mode", "prefer_cc"))).lower()
        enable_diarization = parse_bool(pipeline.get("enable_diarization", False))
        selected_ids = sorted(selected_video_ids(config))
        sample_size = int(pipeline.get("report_sample_size", 6))
        sample_seed = int(pipeline.get("report_sample_seed", 42))
        outlier_limit = int(pipeline.get("report_outlier_limit", 10))
        report_timestamped = parse_bool(pipeline.get("report_timestamped", True))
        report_dir = _resolve_report_dir(paths, normalize_whitespace(str(pipeline.get("report_dir"))))

        conn = duckdb.connect(str(paths.state_db))
        try:
            active_context_id = normalize_whitespace(os.environ.get("PIPELINE_CONTEXT_ID"))
            workflow_rows = _latest_step_rows_for_workflow(conn, workflow_name)
            if active_context_id:
                context_id = _select_context_id(conn, workflow_name=workflow_name, active_context_id=active_context_id)
                step_rows = state.fetch_step_runs(context_id) if context_id else []
                step_names = {normalize_whitespace(str(item.get("step_name"))) for item in step_rows}
                workflow_names = {normalize_whitespace(str(item.get("step_name"))) for item in workflow_rows}
                if len(workflow_names) > len(step_names):
                    step_rows = workflow_rows
                    context_id = normalize_whitespace(str(step_rows[-1].get("context_id"))) if step_rows else context_id
            elif workflow_rows:
                step_rows = workflow_rows
                context_id = normalize_whitespace(str(step_rows[-1].get("context_id"))) if step_rows else ""
            else:
                context_id = _select_context_id(conn, workflow_name=workflow_name, active_context_id=active_context_id)
                step_rows = state.fetch_step_runs(context_id) if context_id else []
            if step_rows:
                latest_by_step: dict[str, dict[str, Any]] = {}
                for row in step_rows:
                    step_name = normalize_whitespace(str(row.get("step_name")))
                    if not step_name:
                        continue
                    previous = latest_by_step.get(step_name)
                    row_started = _to_datetime(row.get("started_at")) or dt.datetime.min
                    prev_started = _to_datetime(previous.get("started_at")) if previous else None
                    if previous is None or (prev_started and row_started >= prev_started) or prev_started is None:
                        latest_by_step[step_name] = row
                step_rows = sorted(
                    latest_by_step.values(),
                    key=lambda item: _to_datetime(item.get("started_at")) or dt.datetime.min,
                )
            scripts_ran: list[dict[str, Any]] = []
            step_timing: list[dict[str, Any]] = []
            segment_step_details: dict[str, Any] = {}
            metrics_step_details: dict[str, Any] = {}
            for row in step_rows:
                step_name = normalize_whitespace(str(row.get("step_name")))
                script_rel = STEP_TO_SCRIPT.get(step_name)
                script_path = str((paths.repo_root / script_rel).resolve()) if script_rel else ""
                details = _parse_details_json(row.get("details_json"))
                if step_name == "segment":
                    segment_step_details = details
                if step_name == "metrics":
                    metrics_step_details = details
                step_error = _truncate(_detail_text(details.get("error")), 220)
                step_items = _step_items_processed(details)
                started_iso = _to_iso(row.get("started_at"))
                finished_iso = _to_iso(row.get("finished_at"))
                duration_sec = _duration_seconds(row.get("started_at"), row.get("finished_at"))
                status = normalize_whitespace(str(row.get("status")))
                if step_name == "report" and status == "running" and normalize_whitespace(str(row.get("run_id"))) == run_id:
                    status = "success"
                    if not finished_iso:
                        now_iso = dt.datetime.now().isoformat(timespec="seconds")
                        finished_iso = now_iso
                        if duration_sec is None:
                            duration_sec = _duration_seconds(row.get("started_at"), now_iso)
                step_reason = _step_reason(details, status=status)

                scripts_ran.append(
                    {
                        "step_name": step_name,
                        "script_path": script_path,
                        "status": status,
                        "n_items_processed": step_items,
                        "reason": step_reason,
                        "error": step_error,
                    }
                )
                step_timing.append(
                    {
                        "step_name": step_name,
                        "status": status,
                        "n_items_processed": step_items,
                        "started_at": started_iso,
                        "finished_at": finished_iso,
                        "duration_sec": duration_sec,
                        "reason": step_reason,
                        "error": step_error,
                    }
                )

            summary = _fetch_one(
                conn.execute(
                    """
                    SELECT
                        COUNT(*) AS videos_total,
                        SUM(CASE WHEN is_eligible THEN 1 ELSE 0 END) AS videos_eligible
                    FROM manifest_inventory
                    """
                ),
                {"videos_total": 0, "videos_eligible": 0},
            )
            if selected_ids:
                selected_manifest = filter_selected_videos(
                    state.fetch_manifest_inventory(eligible_only=False),
                    set(selected_ids),
                )
                summary["selected_videos_total"] = len(selected_manifest)
                summary["selected_videos_eligible"] = sum(1 for row in selected_manifest if bool(row.get("is_eligible")))
            else:
                summary["selected_videos_total"] = summary.get("videos_total", 0)
                summary["selected_videos_eligible"] = summary.get("videos_eligible", 0)

            captions = _fetch_one(
                conn.execute(
                    """
                    SELECT
                        SUM(CASE WHEN is_usable THEN 1 ELSE 0 END) AS captions_usable,
                        COUNT(*) AS captions_rows
                    FROM captions_state
                    """
                ),
                {"captions_usable": 0, "captions_rows": 0},
            )

            normalize_stats = _fetch_one(
                conn.execute(
                    """
                    SELECT
                        COUNT(*) AS normalized_videos,
                        SUM(raw_segment_count) AS raw_segments_total,
                        SUM(dedup_segment_count) AS dedup_segments_total,
                        SUM(chunk_count) AS chunk_total,
                        AVG(raw_segment_count) AS raw_segments_avg,
                        AVG(dedup_segment_count) AS dedup_segments_avg,
                        AVG(chunk_count) AS chunk_avg
                    FROM normalize_state
                    WHERE status = 'success'
                    """
                ),
                {},
            )

            segment_stats = _fetch_one(
                conn.execute(
                    """
                    SELECT
                        COUNT(*) AS segmented_videos,
                        SUM(qa_pairs) AS qa_pairs_total,
                        AVG(qa_pairs) AS qa_pairs_avg,
                        AVG(quality_score) AS quality_avg,
                        MIN(quality_score) AS quality_min,
                        MAX(quality_score) AS quality_max,
                        SUM(CASE WHEN needs_review THEN 1 ELSE 0 END) AS needs_review,
                        SUM(CASE WHEN monologue THEN 1 ELSE 0 END) AS monologues
                    FROM segment_state
                    WHERE status = 'success'
                    """
                ),
                {},
            )

            answer_stats = {}
            anomaly_flag_counts: list[dict[str, Any]] = []
            if paths.processed_answers.exists():
                answer_schema = conn.execute("SELECT * FROM read_parquet(?) LIMIT 0", [str(paths.processed_answers)])
                answer_columns = {col[0] for col in answer_schema.description}
                qa_confidence_expr = (
                    "AVG(qa_confidence) AS avg_qa_confidence" if "qa_confidence" in answer_columns else "NULL::DOUBLE AS avg_qa_confidence"
                )
                invalid_pairs_expr = (
                    "SUM(CASE WHEN COALESCE(pair_is_valid, TRUE) = FALSE THEN 1 ELSE 0 END) AS invalid_pairs"
                    if "pair_is_valid" in answer_columns
                    else "0::BIGINT AS invalid_pairs"
                )
                answer_stats = _fetch_one(
                    conn.execute(
                        f"""
                        SELECT
                            COUNT(*) AS answers_total,
                            AVG(word_count) AS avg_answer_words,
                            quantile_cont(word_count, 0.5) AS median_answer_words,
                            MAX(word_count) AS max_answer_words,
                            {qa_confidence_expr},
                            {invalid_pairs_expr}
                        FROM read_parquet(?)
                        """,
                        [str(paths.processed_answers)],
                    ),
                    {},
                )
                if "anomaly_flags" in answer_columns:
                    anomaly_cursor = conn.execute(
                        """
                        WITH exploded AS (
                            SELECT
                                trim(flag) AS anomaly_flag
                            FROM read_parquet(?), unnest(string_split(coalesce(anomaly_flags, ''), ',')) AS t(flag)
                        )
                        SELECT
                            anomaly_flag,
                            COUNT(*) AS count
                        FROM exploded
                        WHERE anomaly_flag <> ''
                        GROUP BY anomaly_flag
                        ORDER BY count DESC, anomaly_flag
                        """,
                        [str(paths.processed_answers)],
                    )
                    anomaly_flag_counts = [
                        dict(zip([col[0] for col in anomaly_cursor.description], row))
                        for row in anomaly_cursor.fetchall()
                    ]

            outliers_quality = [
                dict(zip([col[0] for col in cursor.description], row))
                for cursor in [
                    conn.execute(
                        """
                        SELECT video_id, quality_score, qa_pairs, answer_rows
                        FROM segment_state
                        WHERE status = 'success'
                        ORDER BY quality_score ASC
                        LIMIT ?
                        """,
                        [outlier_limit],
                    )
                ]
                for row in cursor.fetchall()
            ]

            outliers_qa_high = [
                dict(zip([col[0] for col in cursor.description], row))
                for cursor in [
                    conn.execute(
                        """
                        SELECT video_id, qa_pairs, answer_rows
                        FROM segment_state
                        WHERE status = 'success'
                        ORDER BY qa_pairs DESC
                        LIMIT ?
                        """,
                        [outlier_limit],
                    )
                ]
                for row in cursor.fetchall()
            ]

            outliers_qa_low = [
                dict(zip([col[0] for col in cursor.description], row))
                for cursor in [
                    conn.execute(
                        """
                        SELECT video_id, qa_pairs, answer_rows
                        FROM segment_state
                        WHERE status = 'success' AND qa_pairs > 0
                        ORDER BY qa_pairs ASC
                        LIMIT ?
                        """,
                        [outlier_limit],
                    )
                ]
                for row in cursor.fetchall()
            ]

            outliers_dedup = [
                dict(zip([col[0] for col in cursor.description], row))
                for cursor in [
                    conn.execute(
                        """
                        SELECT
                            video_id,
                            raw_segment_count,
                            dedup_segment_count,
                            chunk_count,
                            raw_segment_count / NULLIF(dedup_segment_count, 0) AS raw_to_dedup_ratio
                        FROM normalize_state
                        WHERE status = 'success'
                        ORDER BY raw_to_dedup_ratio DESC NULLS LAST
                        LIMIT ?
                        """,
                        [outlier_limit],
                    )
                ]
                for row in cursor.fetchall()
            ]

            samples: list[dict[str, Any]] = []
            if paths.processed_answers.exists() and sample_size > 0:
                cursor = conn.execute(
                    """
                    SELECT
                        video_id,
                        interviewee_name,
                        interview_date,
                        question_text,
                        answer_text,
                        word_count
                    FROM read_parquet(?)
                    ORDER BY hash(video_id || '-' || answer_idx || '-') + ?
                    LIMIT ?
                    """,
                    [str(paths.processed_answers), sample_seed, sample_size],
                )
                for row in cursor.fetchall():
                    sample = dict(zip([col[0] for col in cursor.description], row))
                    sample["question_text"] = _truncate(str(sample.get("question_text", "")), 200)
                    sample["answer_text"] = _truncate(str(sample.get("answer_text", "")), 240)
                    samples.append(sample)

            transcribe_videos = state.fetch_transcribe_states()
            transcribe_timing = []
            for row in transcribe_videos:
                video_id = normalize_whitespace(str(row.get("video_id")))
                if selected_ids and video_id not in selected_ids:
                    continue
                transcribe_timing.append(
                    {
                        "video_id": video_id,
                        "status": normalize_whitespace(str(row.get("status"))),
                        "model_name": normalize_whitespace(str(row.get("model_name"))),
                        "duration_sec": (
                            round(float(row.get("duration_sec")), 3)
                            if row.get("duration_sec") is not None
                            else None
                        ),
                        "started_at": _to_iso(row.get("started_at")),
                        "finished_at": _to_iso(row.get("finished_at")),
                        "error": _truncate(normalize_whitespace(str(row.get("error"))), 180),
                    }
                )
            transcribe_timing.sort(key=lambda item: item.get("video_id", ""))

            diarize_videos = state.fetch_diarize_states()
            diarize_timing = []
            for row in diarize_videos:
                video_id = normalize_whitespace(str(row.get("video_id")))
                if selected_ids and video_id not in selected_ids:
                    continue
                diarize_timing.append(
                    {
                        "video_id": video_id,
                        "status": normalize_whitespace(str(row.get("status"))),
                        "backend": normalize_whitespace(str(row.get("backend"))),
                        "num_speakers": int(row.get("num_speakers") or 0),
                        "duration_sec": (
                            round(float(row.get("duration_sec")), 3)
                            if row.get("duration_sec") is not None
                            else None
                        ),
                        "started_at": _to_iso(row.get("started_at")),
                        "finished_at": _to_iso(row.get("finished_at")),
                        "error": _truncate(normalize_whitespace(str(row.get("error"))), 180),
                    }
                )
            diarize_timing.sort(key=lambda item: item.get("video_id", ""))
        finally:
            conn.close()

        raw_total = float(normalize_stats.get("raw_segments_total") or 0)
        dedup_total = float(normalize_stats.get("dedup_segments_total") or 0)
        chunk_total = float(normalize_stats.get("chunk_total") or 0)
        dedup_ratio = raw_total / dedup_total if dedup_total else 0.0
        chunk_ratio = dedup_total / chunk_total if chunk_total else 0.0
        diarize_success = sum(1 for row in diarize_timing if row.get("status") in {"success", "skipped"})
        diarize_failed = sum(1 for row in diarize_timing if row.get("status") == "failed")
        diarize_total_duration = sum(float(row.get("duration_sec") or 0.0) for row in diarize_timing)
        diarize_avg_duration = (
            round(diarize_total_duration / len(diarize_timing), 3) if diarize_timing else 0.0
        )
        effective_segment_config_keys = [
            "turn_gap_s",
            "turn_min_overlap",
            "q_prompt_phrases",
            "q_min_words",
            "q_score_threshold",
            "q_structural_follow_gap_s",
            "q_address_names_from_title",
            "q_address_comma_bonus",
            "reporter_backchannel_max_words",
            "reporter_backchannel_max_s",
            "reporter_interrupt_max_words",
            "reporter_interrupt_max_s",
            "pair_require_question",
            "pair_min_answer_words",
            "qa_anomaly_max_answer_words",
            "qa_anomaly_max_answer_seconds",
            "needs_review_quality_min",
            "needs_review_invalid_pairs",
            "needs_review_invalid_rate",
        ]
        effective_segment_config = {
            key: segment_step_details.get(key)
            for key in effective_segment_config_keys
            if key in segment_step_details
        }
        if "metrics_min_valid_pairs_when_review" in metrics_step_details:
            effective_segment_config["metrics_min_valid_pairs_when_review"] = metrics_step_details.get(
                "metrics_min_valid_pairs_when_review"
            )

        report = {
            "generated_at": utc_now_iso(),
            "workflow_name": workflow_name,
            "transcript_mode": transcript_mode,
            "selected_video_ids": selected_ids,
            "context_id": context_id,
            "scripts_ran": scripts_ran,
            "timing": {
                "steps": step_timing,
                "transcribe_videos": transcribe_timing,
                "diarize_videos": diarize_timing,
            },
            "summary": {**summary, **captions},
            "diarization": {
                "enabled": enable_diarization,
                "videos_total": len(diarize_timing),
                "videos_success": diarize_success,
                "videos_failed": diarize_failed,
                "avg_duration_sec": diarize_avg_duration,
            },
            "normalize": {
                **normalize_stats,
                "raw_to_dedup_ratio": round(dedup_ratio, 3),
                "dedup_to_chunk_ratio": round(chunk_ratio, 3),
            },
            "segment": {
                **segment_stats,
                "reporter_backchannels_squashed_total": int(
                    segment_step_details.get("reporter_backchannels_squashed_total", 0) or 0
                ),
                "reporter_interrupts_ignored_total": int(
                    segment_step_details.get("reporter_interrupts_ignored_total", 0) or 0
                ),
                "ambig_non_boundary_ignored_total": int(
                    segment_step_details.get("ambig_non_boundary_ignored_total", 0) or 0
                ),
                "embedded_question_unattached_tail_warnings": int(
                    segment_step_details.get("embedded_question_unattached_tail_warnings", 0) or 0
                ),
                "questions_detected_total": int(segment_step_details.get("questions_detected_total", 0) or 0),
                "avg_question_score": float(segment_step_details.get("avg_question_score", 0.0) or 0.0),
                "effective_config": effective_segment_config,
            },
            "answers": answer_stats,
            "anomaly_flag_counts": anomaly_flag_counts,
            "outliers": {
                "low_quality": _format_outliers(
                    outliers_quality, ["video_id", "quality_score", "qa_pairs", "answer_rows"]
                ),
                "high_qa_pairs": _format_outliers(outliers_qa_high, ["video_id", "qa_pairs", "answer_rows"]),
                "low_qa_pairs": _format_outliers(outliers_qa_low, ["video_id", "qa_pairs", "answer_rows"]),
                "high_dedup_ratio": _format_outliers(
                    outliers_dedup,
                    ["video_id", "raw_segment_count", "dedup_segment_count", "chunk_count", "raw_to_dedup_ratio"],
                ),
            },
            "samples": samples,
        }

        write_json(paths.exports_report_json, report)

        timestamp_value = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        timestamped_json_path: Path | None = None
        timestamped_md_path: Path | None = None
        if report_timestamped:
            report_dir.mkdir(parents=True, exist_ok=True)
            timestamped_json_path = report_dir / f"report_{timestamp_value}.json"
            write_json(timestamped_json_path, report)

        md_lines = [
            "# Hockey Interview Pipeline Report",
            "",
            f"Generated: {report['generated_at']}",
            f"Workflow: {workflow_name}",
            f"Transcript mode: {transcript_mode}",
            f"Run context ID: {context_id or 'n/a'}",
            f"Selected videos: {', '.join(selected_ids) if selected_ids else '(all eligible)'}",
            "",
            "## Summary",
            "",
            f"- Videos total: {report['summary'].get('videos_total', 0)}",
            f"- Videos eligible: {report['summary'].get('videos_eligible', 0)}",
            f"- Selected videos: {report['summary'].get('selected_videos_total', 0)}",
            f"- Selected eligible: {report['summary'].get('selected_videos_eligible', 0)}",
            f"- Captions usable: {report['summary'].get('captions_usable', 0)}",
            "",
            "## Diarization",
            "",
            f"- Enabled: {report['diarization'].get('enabled', False)}",
            f"- Videos diarized/skipped: {report['diarization'].get('videos_success', 0)}",
            f"- Videos failed: {report['diarization'].get('videos_failed', 0)}",
            f"- Avg diarization duration (sec): {report['diarization'].get('avg_duration_sec', 0)}",
            "",
            "## Normalization (CC dedup + chunking)",
            "",
            f"- Normalized videos: {report['normalize'].get('normalized_videos', 0)}",
            f"- Raw segments total: {report['normalize'].get('raw_segments_total', 0)}",
            f"- Dedup segments total: {report['normalize'].get('dedup_segments_total', 0)}",
            f"- Chunks total: {report['normalize'].get('chunk_total', 0)}",
            f"- Raw→Dedup ratio: {report['normalize'].get('raw_to_dedup_ratio', 0)}",
            f"- Dedup→Chunk ratio: {report['normalize'].get('dedup_to_chunk_ratio', 0)}",
            "",
            "## Segmentation",
            "",
            f"- Segmented videos: {report['segment'].get('segmented_videos', 0)}",
            f"- Q/A pairs total: {report['segment'].get('qa_pairs_total', 0)}",
            f"- Q/A pairs avg: {report['segment'].get('qa_pairs_avg', 0)}",
            f"- Quality avg: {report['segment'].get('quality_avg', 0)}",
            f"- Quality min/max: {report['segment'].get('quality_min', 0)} / {report['segment'].get('quality_max', 0)}",
            f"- Needs review: {report['segment'].get('needs_review', 0)}",
            f"- Monologues: {report['segment'].get('monologues', 0)}",
            f"- Reporter backchannels squashed: {report['segment'].get('reporter_backchannels_squashed_total', 0)}",
            f"- Reporter interrupts ignored: {report['segment'].get('reporter_interrupts_ignored_total', 0)}",
            f"- AMBIG/low-overlap turns ignored: {report['segment'].get('ambig_non_boundary_ignored_total', 0)}",
            f"- Unattached embedded-question warnings: {report['segment'].get('embedded_question_unattached_tail_warnings', 0)}",
            f"- Questions detected: {report['segment'].get('questions_detected_total', 0)}",
            f"- Avg question score: {report['segment'].get('avg_question_score', 0)}",
            "",
            "## Effective Segmentation Knobs",
            "",
            "```json",
            json.dumps(report["segment"].get("effective_config", {}), indent=2, sort_keys=True),
            "```",
            "",
            "## Answer Stats",
            "",
            f"- Answers total: {report['answers'].get('answers_total', 0)}",
            f"- Avg answer words: {report['answers'].get('avg_answer_words', 0)}",
            f"- Median answer words: {report['answers'].get('median_answer_words', 0)}",
            f"- Max answer words: {report['answers'].get('max_answer_words', 0)}",
            f"- Avg QA confidence: {report['answers'].get('avg_qa_confidence', 0)}",
            f"- Invalid pairs: {report['answers'].get('invalid_pairs', 0)}",
            "",
            "## Anomaly Flag Counts",
            "",
            _markdown_table(report.get("anomaly_flag_counts", []), ["anomaly_flag", "count"]),
            "",
            "## Scripts Run",
            "",
            _markdown_table(
                report["scripts_ran"],
                ["step_name", "script_path", "status", "n_items_processed", "reason", "error"],
            ),
            "## Step Timing",
            "",
            _markdown_table(
                report["timing"]["steps"],
                ["step_name", "status", "n_items_processed", "started_at", "finished_at", "duration_sec", "reason", "error"],
            ),
            "## Whisper Transcribe Timing",
            "",
            _markdown_table(
                report["timing"]["transcribe_videos"],
                ["video_id", "status", "model_name", "started_at", "finished_at", "duration_sec", "error"],
            ),
            "",
            "## Diarize Timing",
            "",
            _markdown_table(
                report["timing"]["diarize_videos"],
                ["video_id", "status", "backend", "num_speakers", "started_at", "finished_at", "duration_sec", "error"],
            ),
            "",
            "## Outliers (low quality)",
            "",
            _markdown_table(report["outliers"]["low_quality"], ["video_id", "quality_score", "qa_pairs", "answer_rows"]),
            "## Outliers (high Q/A pairs)",
            "",
            _markdown_table(report["outliers"]["high_qa_pairs"], ["video_id", "qa_pairs", "answer_rows"]),
            "## Outliers (low Q/A pairs)",
            "",
            _markdown_table(report["outliers"]["low_qa_pairs"], ["video_id", "qa_pairs", "answer_rows"]),
            "## Outliers (high CC dedup ratio)",
            "",
            _markdown_table(
                report["outliers"]["high_dedup_ratio"],
                ["video_id", "raw_segment_count", "dedup_segment_count", "chunk_count", "raw_to_dedup_ratio"],
            ),
            "## Sample Q/A Pairs",
            "",
        ]

        for sample in report["samples"]:
            md_lines.append(f"- **{sample.get('interviewee_name', '')}** ({sample.get('video_id', '')})")
            md_lines.append(f"  - Q: {sample.get('question_text', '')}")
            md_lines.append(f"  - A: {sample.get('answer_text', '')}")
            md_lines.append("")

        paths.exports_report_md.parent.mkdir(parents=True, exist_ok=True)
        paths.exports_report_md.write_text("\n".join(md_lines), encoding="utf-8")
        if report_timestamped:
            report_dir.mkdir(parents=True, exist_ok=True)
            timestamped_md_path = report_dir / f"report_{timestamp_value}.md"
            timestamped_md_path.write_text("\n".join(md_lines), encoding="utf-8")

        details = {
            "workflow_name": workflow_name,
            "context_id": context_id,
            "report_json": str(paths.exports_report_json),
            "report_md": str(paths.exports_report_md),
            "timestamped_report_json": str(timestamped_json_path) if timestamped_json_path else "",
            "timestamped_report_md": str(timestamped_md_path) if timestamped_md_path else "",
        }
        state.finish_step(run_id, "success", details)
        logger.info("report complete: %s", json.dumps(details, sort_keys=True))
        print(json.dumps(details, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # pragma: no cover
        state.finish_step(run_id, "failed", {"error": str(exc)})
        logger.exception("report failed")
        return 1
    finally:
        state.close()
