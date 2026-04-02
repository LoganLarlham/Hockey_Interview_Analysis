from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .utils import (
    StateStore,
    build_step_logger,
    ensure_directory_layout,
    filter_selected_videos,
    load_project_config,
    normalize_whitespace,
    read_json,
    resolve_paths,
    selected_video_ids,
    utc_now_iso,
    write_json,
)

try:
    import duckdb
except ModuleNotFoundError:  # pragma: no cover
    duckdb = None


def run(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("export", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("export")

    try:
        if duckdb is None:
            raise ModuleNotFoundError("duckdb is required. Install dependencies with: pip install -r requirements.txt")

        workflow_name = normalize_whitespace(str(config.get("pipeline", {}).get("workflow_name", "default"))) or "default"
        selected_ids = selected_video_ids(config)
        manifest_all = state.fetch_manifest_inventory(eligible_only=False)
        manifest_all = filter_selected_videos(manifest_all, selected_ids)
        caption_states = {row["video_id"]: row for row in state.fetch_caption_states()}
        normalize_states = {row["video_id"]: row for row in state.fetch_normalize_states()}
        segment_states = {row["video_id"]: row for row in state.fetch_segment_states()}

        metrics_rows: list[dict[str, Any]] = []
        answers_rows: list[dict[str, Any]] = []
        if paths.processed_metrics.exists() or paths.processed_answers.exists():
            conn = duckdb.connect()
            try:
                if paths.processed_metrics.exists():
                    metrics_cursor = conn.execute("SELECT * FROM read_parquet(?)", [str(paths.processed_metrics)])
                    metrics_rows = [
                        dict(zip([col[0] for col in metrics_cursor.description], row))
                        for row in metrics_cursor.fetchall()
                    ]

                if paths.processed_answers.exists():
                    answers_schema = conn.execute("SELECT * FROM read_parquet(?) LIMIT 0", [str(paths.processed_answers)])
                    answer_columns = {col[0] for col in answers_schema.description}
                    workflow_select = "workflow_name" if "workflow_name" in answer_columns else "'default' AS workflow_name"
                    qa_method_select = "qa_method" if "qa_method" in answer_columns else "'' AS qa_method"
                    qa_confidence_select = "qa_confidence" if "qa_confidence" in answer_columns else "NULL AS qa_confidence"
                    pair_is_valid_select = (
                        "pair_is_valid" if "pair_is_valid" in answer_columns else "TRUE AS pair_is_valid"
                    )
                    anomaly_flags_select = (
                        "anomaly_flags" if "anomaly_flags" in answer_columns else "'' AS anomaly_flags"
                    )
                    answers_cursor = conn.execute(
                        f"""
                        SELECT
                            video_id,
                            interview_type,
                            interviewee_name,
                            interview_date,
                            transcript_source,
                            {workflow_select},
                            {qa_method_select},
                            {qa_confidence_select},
                            {pair_is_valid_select},
                            {anomaly_flags_select},
                            answer_idx,
                            start_s,
                            end_s,
                            question_text,
                            answer_text,
                            word_count,
                            unique_ratio,
                            speaking_rate_wps
                        FROM read_parquet(?)
                        ORDER BY video_id, answer_idx
                        """,
                        [str(paths.processed_answers)],
                    )
                    answers_rows = [
                        dict(zip([col[0] for col in answers_cursor.description], row))
                        for row in answers_cursor.fetchall()
                    ]
            finally:
                conn.close()

        answers_by_video: dict[str, list[dict[str, Any]]] = {}
        for row in answers_rows:
            video_id = normalize_whitespace(str(row.get("video_id")))
            if not video_id:
                continue
            if selected_ids and video_id not in selected_ids:
                continue
            answers_by_video.setdefault(video_id, []).append(row)

        answers_exports: dict[str, dict[str, Any]] = {}
        for item in manifest_all:
            video_id = normalize_whitespace(str(item.get("video_id")))
            if not video_id:
                continue
            norm_row = normalize_states.get(video_id, {})
            segment_row = segment_states.get(video_id, {})
            norm_path_value = normalize_whitespace(str(norm_row.get("transcript_path")))
            segments: list[dict[str, Any]] = []
            chunks: list[dict[str, Any]] = []
            transcript_source = normalize_whitespace(str(norm_row.get("source_kind")))
            if norm_path_value:
                path = Path(norm_path_value)
                if path.exists():
                    payload = read_json(path)
                    raw_segments = payload.get("segments", [])
                    if isinstance(raw_segments, list):
                        segments = [segment for segment in raw_segments if isinstance(segment, dict)]
                    raw_chunks = payload.get("chunks", [])
                    if isinstance(raw_chunks, list):
                        chunks = [chunk for chunk in raw_chunks if isinstance(chunk, dict)]
                    transcript_source = normalize_whitespace(str(payload.get("transcript_source"))) or transcript_source

            video_answers = answers_by_video.get(video_id, [])
            video_workflow_name = normalize_whitespace(str(video_answers[0].get("workflow_name"))) if video_answers else ""
            video_qa_methods = sorted(
                {
                    normalize_whitespace(str(answer.get("qa_method")))
                    for answer in video_answers
                    if normalize_whitespace(str(answer.get("qa_method")))
                }
            )
            answers_exports[video_id] = {
                "video": {
                    "video_id": video_id,
                    "url": item.get("url", ""),
                    "raw_title": item.get("raw_title", ""),
                    "published_at": item.get("published_at", ""),
                    "interview_type": item.get("interview_type", ""),
                    "interviewee_name": item.get("interviewee_name", ""),
                    "interview_date": item.get("interview_date", ""),
                    "is_eligible": bool(item.get("is_eligible")),
                },
                "segmentation": {
                    "needs_review": bool(segment_row.get("needs_review")),
                    "monologue": bool(segment_row.get("monologue")),
                    "quality_score": segment_row.get("quality_score"),
                    "qa_pairs": segment_row.get("qa_pairs"),
                },
                "transcript_source": transcript_source,
                "workflow_name": video_workflow_name or workflow_name,
                "qa_methods": video_qa_methods,
                "segments": segments,
                "chunks": chunks,
                "answers": video_answers,
            }

        filters = {
            "interview_types": sorted(
                {
                    normalize_whitespace(str(row.get("interview_type")))
                    for row in manifest_all
                    if normalize_whitespace(str(row.get("interview_type")))
                }
            ),
            "interviewees": sorted(
                {
                    normalize_whitespace(str(row.get("interviewee_name")))
                    for row in manifest_all
                    if normalize_whitespace(str(row.get("interviewee_name")))
                }
            ),
        }

        write_json(
            paths.exports_metrics,
            {
                "generated_at": utc_now_iso(),
                "workflow_name": workflow_name,
                "filters": filters,
                "rows": metrics_rows,
            },
        )

        index_videos: list[dict[str, Any]] = []
        for row in manifest_all:
            video_id = normalize_whitespace(str(row.get("video_id")))
            caption_row = caption_states.get(video_id, {})
            normalize_row = normalize_states.get(video_id, {})
            segment_row = segment_states.get(video_id, {})
            index_videos.append(
                {
                    "video_id": video_id,
                    "url": row.get("url", ""),
                    "raw_title": row.get("raw_title", ""),
                    "published_at": row.get("published_at", ""),
                    "interview_type": row.get("interview_type", ""),
                    "interviewee_name": row.get("interviewee_name", ""),
                    "interview_date": row.get("interview_date", ""),
                    "is_eligible": bool(row.get("is_eligible")),
                    "coverage": {
                        "caption_usable": bool(caption_row.get("is_usable")),
                        "normalized": normalize_whitespace(str(normalize_row.get("status"))) == "success",
                        "transcript_source": normalize_whitespace(str(normalize_row.get("source_kind"))),
                        "answers_count": len(answers_by_video.get(video_id, [])),
                        "needs_review": bool(segment_row.get("needs_review")),
                        "monologue": bool(segment_row.get("monologue")),
                        "quality_score": segment_row.get("quality_score"),
                    },
                }
            )

        write_json(
            paths.exports_index,
            {
                "generated_at": utc_now_iso(),
                "workflow_name": workflow_name,
                "videos_total": len(manifest_all),
                "videos_eligible": sum(1 for row in manifest_all if bool(row.get("is_eligible"))),
                "videos_with_captions": sum(1 for row in caption_states.values() if bool(row.get("is_usable"))),
                "videos_with_normalized_transcript": sum(
                    1 for row in normalize_states.values() if normalize_whitespace(str(row.get("status"))) == "success"
                ),
                "videos_with_answers": len(answers_by_video),
                "videos": index_videos,
            },
        )

        paths.exports_answers_dir.mkdir(parents=True, exist_ok=True)
        for existing in paths.exports_answers_dir.glob("*.json"):
            existing.unlink()
        for video_id, payload in answers_exports.items():
            write_json(paths.exports_answers_dir / f"{video_id}.json", payload)

        details = {
            "metrics_rows": len(metrics_rows),
            "answers_videos": len(answers_exports),
            "exports_metrics": str(paths.exports_metrics),
            "exports_index": str(paths.exports_index),
            "exports_answers_dir": str(paths.exports_answers_dir),
            "workflow_name": workflow_name,
            "selected_video_ids": sorted(selected_ids),
        }
        state.finish_step(run_id, "success", details)
        logger.info("export complete: %s", json.dumps(details, sort_keys=True))
        print(json.dumps(details, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # pragma: no cover
        state.finish_step(run_id, "failed", {"error": str(exc)})
        logger.exception("export failed")
        return 1
    finally:
        state.close()


def sync_site(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("sync_site", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("sync_site")

    try:
        destination_value = config.get("site_sync", {}).get("destination")
        if not destination_value:
            raise ValueError("site_sync.destination is missing in the active config")

        destination = Path(destination_value).expanduser()
        if not destination.is_absolute():
            destination = (paths.repo_root / destination).resolve()

        destination.mkdir(parents=True, exist_ok=True)
        answers_destination = destination / "answers"
        answers_destination.mkdir(parents=True, exist_ok=True)

        copied_files = 0
        for source in (paths.exports_metrics, paths.exports_index):
            if source.exists():
                shutil.copy2(source, destination / source.name)
                copied_files += 1

        if paths.exports_answers_dir.exists():
            shutil.rmtree(answers_destination, ignore_errors=True)
            shutil.copytree(paths.exports_answers_dir, answers_destination)
            copied_files += sum(1 for _ in answers_destination.glob("*.json"))

        details = {
            "destination": str(destination),
            "copied_files": copied_files,
        }
        state.finish_step(run_id, "success", details)
        logger.info("sync_site complete: %s", json.dumps(details, sort_keys=True))
        print(json.dumps(details, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # pragma: no cover
        state.finish_step(run_id, "failed", {"error": str(exc)})
        logger.exception("sync_site failed")
        return 1
    finally:
        state.close()
