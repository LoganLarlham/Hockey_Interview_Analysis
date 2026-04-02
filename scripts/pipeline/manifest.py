from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

from .utils import (
    StateStore,
    build_step_logger,
    ensure_directory_layout,
    load_project_config,
    load_yaml,
    merge_error_messages,
    normalize_whitespace,
    parse_bool,
    parse_interview_date,
    read_csv_rows,
    resolve_paths,
    run_yt_dlp,
    yt_dlp_runtime_args,
    write_csv,
)


MANIFEST_FIELDS = [
    "video_id",
    "url",
    "raw_title",
    "published_at",
    "interview_type",
    "interviewee_name",
    "interview_date",
    "is_eligible",
    "parse_error",
    "force_include",
    "force_exclude",
]


class TitleParser:
    def __init__(self, patterns: list[str], allowed_interview_types: list[str]):
        if not patterns:
            raise ValueError("No title regex patterns configured")
        if not allowed_interview_types:
            raise ValueError("No allowed interview types configured")

        self.patterns = [re.compile(pattern) for pattern in patterns]
        self.allowed_interview_types = {normalize_whitespace(item).upper() for item in allowed_interview_types}

    @classmethod
    def from_regex_config(cls, regex_config_path: Path) -> "TitleParser":
        config = load_yaml(regex_config_path)
        raw_patterns = config.get("title_patterns", [])
        allowed_types = config.get("allowed_interview_types", [])

        patterns = []
        for item in raw_patterns:
            if isinstance(item, dict) and item.get("pattern"):
                patterns.append(str(item["pattern"]))

        return cls(patterns=patterns, allowed_interview_types=allowed_types)

    def parse(self, raw_title: str) -> tuple[dict[str, str], str]:
        title = normalize_whitespace(raw_title)
        for pattern in self.patterns:
            match = pattern.match(title)
            if not match:
                continue

            interview_type = normalize_whitespace(match.groupdict().get("interview_type")).upper()
            interviewee_name = normalize_whitespace(match.groupdict().get("interviewee_name"))
            interview_date_raw = normalize_whitespace(match.groupdict().get("interview_date"))
            interview_date, date_error = parse_interview_date(interview_date_raw)

            if date_error:
                return {}, f"invalid interview_date: {date_error}"
            if interview_type not in self.allowed_interview_types:
                return {}, f"unsupported interview_type: {interview_type}"
            if not interviewee_name:
                return {}, "missing interviewee_name"

            return (
                {
                    "interview_type": interview_type,
                    "interviewee_name": interviewee_name,
                    "interview_date": interview_date,
                },
                "",
            )

        return {}, "title did not match configured patterns"


def fetch_playlist_entries(playlist_url: str, logger, runtime_args: list[str]) -> list[dict[str, Any]]:
    args = [*runtime_args, "--flat-playlist", "--dump-single-json", "--no-warnings", playlist_url]
    output = run_yt_dlp(args, logger=logger)
    payload = json.loads(output)
    entries = payload.get("entries", [])
    return [entry for entry in entries if isinstance(entry, dict) and entry.get("id")]


def _format_published_at(entry: dict[str, Any]) -> str:
    upload_date = normalize_whitespace(str(entry.get("upload_date") or ""))
    if upload_date:
        try:
            parsed = dt.datetime.strptime(upload_date, "%Y%m%d")
            return parsed.date().isoformat()
        except ValueError:
            return ""

    timestamp = entry.get("timestamp") or entry.get("release_timestamp")
    if isinstance(timestamp, (int, float)):
        return dt.datetime.fromtimestamp(int(timestamp), tz=dt.timezone.utc).date().isoformat()
    return ""


def _build_base_record(entry: dict[str, Any]) -> dict[str, Any]:
    video_id = str(entry.get("id", "")).strip()
    return {
        "video_id": video_id,
        "url": f"https://www.youtube.com/watch?v={video_id}" if video_id else "",
        "raw_title": normalize_whitespace(str(entry.get("title", ""))),
        "published_at": _format_published_at(entry),
        "interview_type": "",
        "interviewee_name": "",
        "interview_date": "",
        "is_eligible": False,
        "parse_error": "",
        "force_include": False,
        "force_exclude": False,
    }


def load_title_overrides(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv_rows(path)
    overrides: dict[str, dict[str, str]] = {}
    for row in rows:
        video_id = normalize_whitespace(row.get("video_id"))
        if not video_id:
            continue
        overrides[video_id] = row
    return overrides


def apply_override(record: dict[str, Any], override: dict[str, str] | None, allowed_types: set[str]) -> None:
    if not override:
        return

    record["force_include"] = parse_bool(override.get("force_include"))
    record["force_exclude"] = parse_bool(override.get("force_exclude"))

    override_type = normalize_whitespace(override.get("interview_type")).upper()
    override_name = normalize_whitespace(override.get("interviewee_name"))
    override_date = normalize_whitespace(override.get("interview_date"))

    errors: list[str] = []

    if override_type:
        if override_type in allowed_types:
            record["interview_type"] = override_type
        else:
            errors.append(f"override interview_type not allowed: {override_type}")

    if override_name:
        record["interviewee_name"] = override_name

    if override_date:
        parsed_date, date_error = parse_interview_date(override_date)
        if date_error:
            errors.append(f"override interview_date invalid: {override_date}")
        else:
            record["interview_date"] = parsed_date

    if errors:
        record["parse_error"] = merge_error_messages(record.get("parse_error", ""), "; ".join(errors))


def finalize_eligibility(record: dict[str, Any], allowed_types: set[str]) -> None:
    interview_type = normalize_whitespace(record.get("interview_type")).upper()
    interviewee_name = normalize_whitespace(record.get("interviewee_name"))
    interview_date = normalize_whitespace(record.get("interview_date"))
    metadata_complete = bool(interview_type and interviewee_name and interview_date)

    if interview_type and interview_type not in allowed_types:
        record["parse_error"] = merge_error_messages(record.get("parse_error", ""), "unsupported interview_type")

    eligible = metadata_complete and interview_type in allowed_types

    if record.get("force_exclude"):
        eligible = False
    elif record.get("force_include"):
        if metadata_complete and interview_type in allowed_types:
            eligible = True
        else:
            eligible = False
            record["parse_error"] = merge_error_messages(
                record.get("parse_error", ""),
                "force_include ignored because required metadata is incomplete",
            )

    if not eligible and not record.get("parse_error"):
        record["parse_error"] = "missing required parsed fields"

    record["interview_type"] = interview_type
    record["interviewee_name"] = interviewee_name
    record["interview_date"] = interview_date
    record["is_eligible"] = bool(eligible)


def run(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("manifest", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("manifest")

    try:
        workflow_name = normalize_whitespace(str(config.get("pipeline", {}).get("workflow_name", "default"))) or "default"
        parser = TitleParser.from_regex_config(paths.regex_config)
        playlist_url = config["playlist"]["url"]
        runtime_args = yt_dlp_runtime_args(config)
        entries = fetch_playlist_entries(
            playlist_url=playlist_url,
            logger=logger,
            runtime_args=runtime_args,
        )

        min_expected = int(config.get("pipeline", {}).get("playlist_min_expected_videos", 0))
        if min_expected > 0 and len(entries) < min_expected:
            raise RuntimeError(
                "Playlist enumeration appears truncated: fetched "
                f"{len(entries)} videos, expected at least {min_expected}. "
                "This is usually caused by yt-dlp config/extractor issues."
            )
        overrides = load_title_overrides(paths.title_overrides)

        records: list[dict[str, Any]] = []
        for entry in entries:
            record = _build_base_record(entry)
            parsed, parse_error = parser.parse(record["raw_title"])
            record.update(parsed)
            record["parse_error"] = parse_error

            apply_override(
                record=record,
                override=overrides.get(record["video_id"]),
                allowed_types=parser.allowed_interview_types,
            )
            finalize_eligibility(record=record, allowed_types=parser.allowed_interview_types)
            records.append(record)

        records.sort(key=lambda item: (item["interview_date"], item["video_id"]))
        write_csv(paths.manifest_csv, MANIFEST_FIELDS, records)
        state.replace_manifest_inventory(records)

        details = {
            "videos_total": len(records),
            "videos_eligible": sum(1 for item in records if item["is_eligible"]),
            "playlist_url": playlist_url,
            "manifest_csv": str(paths.manifest_csv),
            "yt_dlp_runtime_args": runtime_args,
            "workflow_name": workflow_name,
        }
        state.finish_step(run_id, "success", details)
        logger.info("Manifest complete: %s", json.dumps(details, sort_keys=True))
        print(json.dumps(details, indent=2, sort_keys=True))
        return 0

    except FileNotFoundError as exc:
        error_message = f"Missing executable or file: {exc}"
        state.finish_step(run_id, "failed", {"error": error_message})
        logger.error(error_message)
        return 1
    except Exception as exc:  # pragma: no cover
        error_message = str(exc)
        state.finish_step(run_id, "failed", {"error": error_message})
        logger.exception("Manifest failed")
        return 1
    finally:
        state.close()
