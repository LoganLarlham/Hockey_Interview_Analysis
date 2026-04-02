from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

from .utils import (
    StateStore,
    build_step_logger,
    command_exists,
    ensure_directory_layout,
    filter_selected_videos,
    load_project_config,
    normalize_whitespace,
    resolve_paths,
    run_command,
    selected_video_ids,
    sha256_file,
    utc_now,
)


def _caption_usable_map(state: StateStore) -> dict[str, bool]:
    output: dict[str, bool] = {}
    for row in state.fetch_caption_states():
        video_id = normalize_whitespace(str(row.get("video_id")))
        if video_id:
            output[video_id] = bool(row.get("is_usable"))
    return output


def _audio_state_map(state: StateStore) -> dict[str, dict[str, object]]:
    output: dict[str, dict[str, object]] = {}
    for row in state.fetch_audio_states():
        video_id = normalize_whitespace(str(row.get("video_id")))
        if video_id:
            output[video_id] = row
    return output


def _transcript_path(transcripts_dir: Path, video_id: str) -> Path:
    return transcripts_dir / f"{video_id}.whisper.json"


def _whisper_default_output_path(transcripts_dir: Path, video_id: str) -> Path:
    return transcripts_dir / f"{video_id}.json"


def _store_transcribe_state(
    state: StateStore,
    *,
    video_id: str,
    audio_hash: str,
    model_name: str,
    transcript_path: Path | None,
    duration_sec: float,
    started_at,
    finished_at,
    status: str,
    error: str,
) -> None:
    transcript_hash = ""
    output_path = ""
    if transcript_path and transcript_path.exists():
        transcript_hash = sha256_file(transcript_path)
        output_path = str(transcript_path)
    state.upsert_transcribe_state(
        {
            "video_id": video_id,
            "audio_hash": audio_hash,
            "model_name": model_name,
            "transcript_path": output_path,
            "transcript_hash": transcript_hash,
            "duration_sec": duration_sec,
            "started_at": started_at,
            "finished_at": finished_at,
            "status": status,
            "error": error,
        }
    )


def _resolve_audio_path(audio_row: dict[str, object], raw_audio_dir: Path, video_id: str) -> Path | None:
    audio_path_value = normalize_whitespace(str(audio_row.get("audio_path") or ""))
    if audio_path_value:
        path = Path(audio_path_value)
        if path.exists():
            return path
    matches = sorted(path for path in raw_audio_dir.glob(f"{video_id}.*") if path.is_file())
    if not matches:
        return None
    return matches[0]


def _run_whisper(audio_path: Path, transcripts_dir: Path, model_name: str, logger) -> None:
    base_command = [
        "--model",
        model_name,
        "--language",
        "en",
        "--output_format",
        "json",
        "--output_dir",
        str(transcripts_dir),
        str(audio_path),
    ]

    if command_exists("whisper"):
        run_command(["whisper", *base_command], logger=logger)
        return

    # Fallback to module invocation when CLI script is unavailable.
    run_command([sys.executable, "-m", "whisper", *base_command], logger=logger)


def _whisper_runtime_available() -> bool:
    if command_exists("whisper"):
        return True
    return importlib.util.find_spec("whisper") is not None


def _process_video(
    state: StateStore,
    *,
    video_id: str,
    audio_path: Path,
    transcripts_dir: Path,
    model_name: str,
    logger,
) -> str:
    started_at = utc_now()
    start_perf = time.perf_counter()

    def store(status: str, error: str, path: Path | None) -> str:
        finished_at = utc_now()
        duration_sec = max(0.0, time.perf_counter() - start_perf)
        _store_transcribe_state(
            state,
            video_id=video_id,
            audio_hash=audio_hash,
            model_name=model_name,
            transcript_path=path,
            duration_sec=duration_sec,
            started_at=started_at,
            finished_at=finished_at,
            status=status,
            error=error,
        )
        return status

    audio_hash = sha256_file(audio_path)
    transcript_path = _transcript_path(transcripts_dir, video_id)
    whisper_default_path = _whisper_default_output_path(transcripts_dir, video_id)
    previous = state.get_transcribe_state(video_id)

    if previous and normalize_whitespace(str(previous.get("status"))) == "success":
        matches_inputs = (
            normalize_whitespace(str(previous.get("audio_hash"))) == audio_hash
            and normalize_whitespace(str(previous.get("model_name"))) == model_name
        )
        if matches_inputs and transcript_path.exists():
            current_hash = sha256_file(transcript_path)
            if current_hash == normalize_whitespace(str(previous.get("transcript_hash"))):
                store("success", "", transcript_path)
                return "skipped"

    if transcript_path.exists():
        store("success", "", transcript_path)
        return "reused"

    try:
        _run_whisper(audio_path=audio_path, transcripts_dir=transcripts_dir, model_name=model_name, logger=logger)
    except RuntimeError as exc:
        store("failed", str(exc), None)
        return "failed"

    if whisper_default_path.exists() and whisper_default_path != transcript_path:
        if transcript_path.exists():
            transcript_path.unlink()
        whisper_default_path.replace(transcript_path)

    if not transcript_path.exists():
        store("failed", "whisper output json missing", None)
        return "failed"

    store("success", "", transcript_path)
    return "transcribed"


def run(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("transcribe", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("transcribe")

    try:
        model_name = normalize_whitespace(str(config.get("pipeline", {}).get("whisper_model") or "small.en"))
        transcript_mode = normalize_whitespace(str(config.get("pipeline", {}).get("transcript_mode", "prefer_cc"))).lower()
        force_whisper = transcript_mode == "force_whisper"
        workflow_name = normalize_whitespace(str(config.get("pipeline", {}).get("workflow_name", "default"))) or "default"
        selected_ids = selected_video_ids(config)
        inventory = state.fetch_manifest_inventory(eligible_only=True)
        inventory = filter_selected_videos(inventory, selected_ids)
        captions_usable = _caption_usable_map(state)
        audio_by_video = _audio_state_map(state)

        counters = {
            "videos_total": len(inventory),
            "not_needed": 0,
            "transcribed": 0,
            "reused": 0,
            "skipped": 0,
            "failed": 0,
        }

        if force_whisper and not _whisper_runtime_available():
            for item in inventory:
                video_id = normalize_whitespace(str(item.get("video_id")))
                if not video_id:
                    continue
                started_at = utc_now()
                _store_transcribe_state(
                    state,
                    video_id=video_id,
                    audio_hash="",
                    model_name=model_name,
                    transcript_path=None,
                    duration_sec=0.0,
                    started_at=started_at,
                    finished_at=utc_now(),
                    status="failed",
                    error=(
                        "Whisper runtime unavailable. Install dependencies with "
                        "`.venv/bin/pip install -r requirements.txt` and ensure ffmpeg is installed."
                    ),
                )
                counters["failed"] += 1
            details = {
                **counters,
                "transcripts_dir": str(paths.transcripts_dir),
                "whisper_model": model_name,
                "transcript_mode": transcript_mode,
                "workflow_name": workflow_name,
                "selected_video_ids": sorted(selected_ids),
                "error": "whisper runtime unavailable",
            }
            state.finish_step(run_id, "failed", details)
            logger.error("transcribe failed: %s", json.dumps(details, sort_keys=True))
            print(json.dumps(details, indent=2, sort_keys=True))
            return 1

        for item in inventory:
            video_id = normalize_whitespace(str(item.get("video_id")))
            if not video_id:
                continue
            started_at = utc_now()
            start_perf = time.perf_counter()

            def store_basic(status: str, error: str) -> None:
                finished_at = utc_now()
                _store_transcribe_state(
                    state,
                    video_id=video_id,
                    audio_hash="",
                    model_name=model_name,
                    transcript_path=None,
                    duration_sec=max(0.0, time.perf_counter() - start_perf),
                    started_at=started_at,
                    finished_at=finished_at,
                    status=status,
                    error=error,
                )

            if not force_whisper and captions_usable.get(video_id, False):
                store_basic("not_needed", "")
                counters["not_needed"] += 1
                continue

            audio_row = audio_by_video.get(video_id, {})
            if normalize_whitespace(str(audio_row.get("status"))) != "success":
                store_basic("failed", "audio not available")
                counters["failed"] += 1
                continue

            audio_path = _resolve_audio_path(audio_row, paths.raw_audio_dir, video_id)
            if audio_path is None:
                store_basic("failed", "audio path missing")
                counters["failed"] += 1
                continue

            outcome = _process_video(
                state,
                video_id=video_id,
                audio_path=audio_path,
                transcripts_dir=paths.transcripts_dir,
                model_name=model_name,
                logger=logger,
            )
            counters[outcome] += 1
            logger.info("transcribe[%s] -> %s", video_id, outcome)

        details = {
            **counters,
            "transcripts_dir": str(paths.transcripts_dir),
            "whisper_model": model_name,
            "transcript_mode": transcript_mode,
            "workflow_name": workflow_name,
            "selected_video_ids": sorted(selected_ids),
        }
        if force_whisper and counters["failed"] > 0:
            state.finish_step(run_id, "failed", details)
            logger.error("transcribe completed with failures in force_whisper mode: %s", json.dumps(details, sort_keys=True))
            print(json.dumps(details, indent=2, sort_keys=True))
            return 1
        state.finish_step(run_id, "success", details)
        logger.info("transcribe complete: %s", json.dumps(details, sort_keys=True))
        print(json.dumps(details, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # pragma: no cover
        state.finish_step(run_id, "failed", {"error": str(exc)})
        logger.exception("transcribe failed")
        return 1
    finally:
        state.close()
