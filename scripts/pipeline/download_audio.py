from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .utils import (
    StateStore,
    build_step_logger,
    ensure_directory_layout,
    filter_selected_videos,
    load_project_config,
    normalize_whitespace,
    resolve_paths,
    run_yt_dlp,
    selected_video_ids,
    sha256_file,
    yt_dlp_runtime_args,
)


def _audio_candidates(raw_audio_dir: Path, video_id: str) -> list[Path]:
    return sorted({path for path in raw_audio_dir.glob(f"{video_id}.*") if path.is_file()})


def _choose_audio_file(raw_audio_dir: Path, video_id: str) -> Path | None:
    candidates = _audio_candidates(raw_audio_dir, video_id)
    if not candidates:
        return None
    candidates.sort(key=lambda item: (0 if item.suffix.lower() == ".m4a" else 1, len(item.name)))
    return candidates[0]


def _download_audio(
    *,
    url: str,
    raw_audio_dir: Path,
    video_id: str,
    runtime_args: list[str],
    logger,
) -> None:
    args = [
        *runtime_args,
        "--no-warnings",
        "--no-playlist",
        "-f",
        "bestaudio[ext=m4a]/bestaudio",
        "--output",
        str(raw_audio_dir / f"{video_id}.%(ext)s"),
        url,
    ]
    run_yt_dlp(args, logger=logger)


def _store_audio_state(
    state: StateStore,
    *,
    video_id: str,
    audio_path: Path | None,
    status: str,
    error: str,
) -> None:
    audio_hash = ""
    resolved_path = ""
    if audio_path and audio_path.exists():
        audio_hash = sha256_file(audio_path)
        resolved_path = str(audio_path)

    state.upsert_audio_state(
        {
            "video_id": video_id,
            "audio_path": resolved_path,
            "audio_hash": audio_hash,
            "status": status,
            "error": error,
        }
    )


def _captions_usable_map(state: StateStore) -> dict[str, bool]:
    output: dict[str, bool] = {}
    for row in state.fetch_caption_states():
        video_id = normalize_whitespace(str(row.get("video_id")))
        if not video_id:
            continue
        output[video_id] = bool(row.get("is_usable"))
    return output


def _process_video(
    state: StateStore,
    *,
    video_id: str,
    url: str,
    raw_audio_dir: Path,
    runtime_args: list[str],
    logger,
) -> str:
    previous = state.get_audio_state(video_id)
    existing = _choose_audio_file(raw_audio_dir, video_id)
    if existing and existing.exists():
        existing_hash = sha256_file(existing)
        previous_hash = normalize_whitespace(str(previous.get("audio_hash"))) if previous else ""
        if previous and normalize_whitespace(str(previous.get("status"))) == "success" and previous_hash == existing_hash:
            _store_audio_state(state, video_id=video_id, audio_path=existing, status="success", error="")
            return "skipped"

        _store_audio_state(state, video_id=video_id, audio_path=existing, status="success", error="")
        return "reused"

    try:
        _download_audio(
            url=url,
            raw_audio_dir=raw_audio_dir,
            video_id=video_id,
            runtime_args=runtime_args,
            logger=logger,
        )
    except RuntimeError as exc:
        _store_audio_state(state, video_id=video_id, audio_path=None, status="failed", error=str(exc))
        return "failed"

    downloaded = _choose_audio_file(raw_audio_dir, video_id)
    if not downloaded:
        _store_audio_state(state, video_id=video_id, audio_path=None, status="failed", error="audio file not found")
        return "failed"

    _store_audio_state(state, video_id=video_id, audio_path=downloaded, status="success", error="")
    return "downloaded"


def run(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("download_audio", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("download_audio")

    try:
        selected_ids = selected_video_ids(config)
        workflow_name = normalize_whitespace(str(config.get("pipeline", {}).get("workflow_name", "default"))) or "default"
        transcript_mode = normalize_whitespace(str(config.get("pipeline", {}).get("transcript_mode", "prefer_cc"))).lower()
        force_whisper = transcript_mode == "force_whisper"
        inventory = state.fetch_manifest_inventory(eligible_only=True)
        inventory = filter_selected_videos(inventory, selected_ids)
        captions_usable = _captions_usable_map(state)
        runtime_args = yt_dlp_runtime_args(config)

        counters = {
            "videos_total": len(inventory),
            "not_needed": 0,
            "downloaded": 0,
            "reused": 0,
            "skipped": 0,
            "failed": 0,
        }

        for item in inventory:
            video_id = normalize_whitespace(str(item.get("video_id")))
            if not video_id:
                continue
            if not force_whisper and captions_usable.get(video_id, False):
                _store_audio_state(state, video_id=video_id, audio_path=None, status="not_needed", error="")
                counters["not_needed"] += 1
                continue

            url = normalize_whitespace(str(item.get("url"))) or f"https://www.youtube.com/watch?v={video_id}"
            outcome = _process_video(
                state,
                video_id=video_id,
                url=url,
                raw_audio_dir=paths.raw_audio_dir,
                runtime_args=runtime_args,
                logger=logger,
            )
            counters[outcome] += 1
            logger.info("download_audio[%s] -> %s", video_id, outcome)

        details = {
            **counters,
            "raw_audio_dir": str(paths.raw_audio_dir),
            "workflow_name": workflow_name,
            "transcript_mode": transcript_mode,
            "selected_video_ids": sorted(selected_ids),
        }
        state.finish_step(run_id, "success", details)
        logger.info("download_audio complete: %s", json.dumps(details, sort_keys=True))
        print(json.dumps(details, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # pragma: no cover
        state.finish_step(run_id, "failed", {"error": str(exc)})
        logger.exception("download_audio failed")
        return 1
    finally:
        state.close()
