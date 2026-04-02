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
    parse_bool,
    read_csv_rows,
    resolve_paths,
    run_yt_dlp,
    selected_video_ids,
    sha256_file,
    yt_dlp_runtime_args,
)


def _caption_candidates(captions_dir: Path, video_id: str) -> list[Path]:
    matches: list[Path] = []
    for pattern in (f"{video_id}*.vtt", f"{video_id}*.srt"):
        matches.extend(captions_dir.glob(pattern))
    return sorted({path for path in matches})


def _candidate_rank(path: Path, video_id: str) -> tuple[int, int, int, int]:
    suffix = path.suffix.lower()
    name = path.name.lower()
    exact_name = path.stem == video_id
    has_en_hint = f"{video_id}.en" in name
    return (
        0 if exact_name else 1,
        0 if suffix == ".vtt" else 1,
        0 if has_en_hint else 1,
        len(name),
    )


def _choose_caption_file(captions_dir: Path, video_id: str) -> tuple[Path | None, list[Path]]:
    candidates = _caption_candidates(captions_dir, video_id)
    if not candidates:
        return None, []
    chosen = sorted(candidates, key=lambda item: _candidate_rank(item, video_id))[0]
    return chosen, candidates


def _canonicalize_caption_file(chosen: Path, candidates: list[Path], video_id: str) -> Path:
    target = chosen.parent / f"{video_id}{chosen.suffix.lower()}"
    if chosen != target:
        if target.exists():
            target.unlink()
        shutil.move(str(chosen), str(target))

    for candidate in candidates:
        if candidate == target:
            continue
        if candidate.exists():
            candidate.unlink()
    return target


def _caption_char_count(path: Path) -> int:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return len("".join(text.split()))


def _evaluate_caption(path: Path, min_chars: int) -> tuple[bool, int, str]:
    if not path.exists():
        return False, 0, "caption file missing"
    chars = _caption_char_count(path)
    if chars < min_chars:
        return False, chars, f"caption too short ({chars} < {min_chars})"
    return True, chars, ""


def _yt_dlp_caption_download(
    url: str,
    captions_dir: Path,
    video_id: str,
    use_auto: bool,
    runtime_args: list[str],
    logger,
) -> str:
    args = [
        *runtime_args,
        "--skip-download",
        "--no-warnings",
        "--no-playlist",
        "--sub-langs",
        "en.*,en",
        "--sub-format",
        "vtt/srt/best",
        "--output",
        str(captions_dir / f"{video_id}.%(ext)s"),
    ]
    args.append("--write-auto-sub" if use_auto else "--write-sub")
    args.append(url)
    return run_yt_dlp(args, logger=logger)


def _load_eligible_inventory(state: StateStore, manifest_csv: Path) -> list[dict[str, Any]]:
    records = state.fetch_manifest_inventory(eligible_only=True)
    if records:
        return records

    rows = read_csv_rows(manifest_csv)
    fallback: list[dict[str, Any]] = []
    for row in rows:
        if not parse_bool(row.get("is_eligible")):
            continue
        video_id = normalize_whitespace(row.get("video_id"))
        if not video_id:
            continue
        fallback.append(
            {
                "video_id": video_id,
                "url": normalize_whitespace(row.get("url")) or f"https://www.youtube.com/watch?v={video_id}",
            }
        )
    return fallback


def _store_caption_state(
    state: StateStore,
    *,
    video_id: str,
    caption_path: Path | None,
    source_kind: str,
    char_count: int,
    is_usable: bool,
    status: str,
    error: str,
) -> None:
    caption_format = ""
    caption_hash = ""
    if caption_path and caption_path.exists():
        caption_format = caption_path.suffix.lower().lstrip(".")
        caption_hash = sha256_file(caption_path)

    state.upsert_caption_state(
        {
            "video_id": video_id,
            "caption_path": str(caption_path) if caption_path else "",
            "caption_format": caption_format,
            "caption_hash": caption_hash,
            "source_kind": source_kind,
            "char_count": char_count,
            "is_usable": is_usable,
            "status": status,
            "error": error,
        }
    )


def _process_video(
    state: StateStore,
    *,
    video_id: str,
    url: str,
    captions_dir: Path,
    min_chars: int,
    runtime_args: list[str],
    logger,
) -> str:
    previous_state = state.get_caption_state(video_id)
    chosen, candidates = _choose_caption_file(captions_dir, video_id)
    if chosen:
        canonical = _canonicalize_caption_file(chosen, candidates, video_id)
        usable, char_count, error = _evaluate_caption(canonical, min_chars)
        if usable:
            current_hash = sha256_file(canonical)
            hash_matches = (
                previous_state is not None
                and bool(previous_state.get("is_usable"))
                and normalize_whitespace(str(previous_state.get("caption_hash"))) == current_hash
            )
            _store_caption_state(
                state,
                video_id=video_id,
                caption_path=canonical,
                source_kind=normalize_whitespace(str(previous_state.get("source_kind"))) or "existing",
                char_count=char_count,
                is_usable=True,
                status="success",
                error="",
            )
            return "skipped" if hash_matches else "reused"

    for source_kind, use_auto in (("official", False), ("auto", True)):
        command_error = ""
        try:
            _yt_dlp_caption_download(
                url=url,
                captions_dir=captions_dir,
                video_id=video_id,
                use_auto=use_auto,
                runtime_args=runtime_args,
                logger=logger,
            )
        except RuntimeError as exc:
            command_error = str(exc)
            logger.warning("%s captions command reported an error for %s: %s", source_kind, video_id, exc)

        chosen, candidates = _choose_caption_file(captions_dir, video_id)
        if not chosen:
            if command_error:
                logger.info("No caption artifact found after %s attempt for %s", source_kind, video_id)
            continue

        canonical = _canonicalize_caption_file(chosen, candidates, video_id)
        usable, char_count, error = _evaluate_caption(canonical, min_chars)
        if usable:
            _store_caption_state(
                state,
                video_id=video_id,
                caption_path=canonical,
                source_kind=source_kind,
                char_count=char_count,
                is_usable=True,
                status="success",
                error="",
            )
            if command_error:
                logger.info("Using %s caption artifact for %s despite command error", source_kind, video_id)
            return "downloaded"

        logger.warning("Downloaded %s caption unusable for %s: %s", source_kind, video_id, error)

    _store_caption_state(
        state,
        video_id=video_id,
        caption_path=None,
        source_kind="none",
        char_count=0,
        is_usable=False,
        status="failed",
        error="no usable caption found",
    )
    return "failed"


def run(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("captions", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("captions")

    try:
        workflow_name = normalize_whitespace(str(config.get("pipeline", {}).get("workflow_name", "default"))) or "default"
        min_chars = int(config.get("pipeline", {}).get("captions_min_chars", 50))
        if min_chars < 1:
            raise ValueError("pipeline.captions_min_chars must be >= 1")
        runtime_args = yt_dlp_runtime_args(config)
        selected_ids = selected_video_ids(config)

        inventory = _load_eligible_inventory(state=state, manifest_csv=paths.manifest_csv)
        inventory = filter_selected_videos(inventory, selected_ids)
        counters = {"videos_total": len(inventory), "downloaded": 0, "reused": 0, "skipped": 0, "failed": 0}

        for item in inventory:
            video_id = normalize_whitespace(str(item.get("video_id")))
            if not video_id:
                continue

            url = normalize_whitespace(str(item.get("url"))) or f"https://www.youtube.com/watch?v={video_id}"
            outcome = _process_video(
                state=state,
                video_id=video_id,
                url=url,
                captions_dir=paths.captions_dir,
                min_chars=min_chars,
                runtime_args=runtime_args,
                logger=logger,
            )
            counters[outcome] += 1
            logger.info("captions[%s] -> %s", video_id, outcome)

        details = {
            **counters,
            "captions_dir": str(paths.captions_dir),
            "captions_min_chars": min_chars,
            "workflow_name": workflow_name,
            "selected_video_ids": sorted(selected_ids),
        }
        state.finish_step(run_id, "success", details)
        logger.info("Captions step complete: %s", json.dumps(details, sort_keys=True))
        print(json.dumps(details, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # pragma: no cover
        state.finish_step(run_id, "failed", {"error": str(exc)})
        logger.exception("Captions step failed")
        return 1
    finally:
        state.close()
