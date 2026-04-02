from __future__ import annotations

import hashlib
import html
import json
import math
import re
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
    sha256_file,
    utc_now_iso,
    write_json,
)


TIMESTAMP_PATTERN = re.compile(r"(?P<start>[^ ]+)\s*-->\s*(?P<end>[^ ]+)")
TAG_PATTERN = re.compile(r"<[^>]+>")
BRACKET_PATTERN = re.compile(r"\[[^\]]+\]")
WORD_PATTERN = re.compile(r"[A-Za-z0-9']+")
SPEAKER_CUE = ">>"
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
QUESTION_STARTERS = (
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
    "can",
    "could",
    "did",
    "do",
    "does",
    "is",
    "are",
    "was",
    "were",
    "will",
    "would",
    "have",
    "has",
    "had",
)
AMBIG_SPEAKER_ID = "AMBIG"


def _parse_timecode(value: str) -> float:
    clean = normalize_whitespace(value).replace(",", ".")
    parts = clean.split(":")
    if len(parts) == 2:
        hours = 0
        minutes, seconds = parts
    elif len(parts) == 3:
        hours, minutes, seconds = parts
    else:
        raise ValueError(f"invalid timecode: {value}")
    return float(hours) * 3600.0 + float(minutes) * 60.0 + float(seconds)


def _clean_caption_text(text: str) -> str:
    unescaped = html.unescape(text or "")
    cleaned = TAG_PATTERN.sub("", unescaped)
    cleaned = BRACKET_PATTERN.sub("", cleaned)
    return normalize_whitespace(cleaned)


def _strip_speaker_cue(text: str) -> str:
    return normalize_whitespace(text.replace(SPEAKER_CUE, " "))


def _normalize_for_compare(text: str) -> str:
    cleaned = _strip_speaker_cue(_clean_caption_text(text)).lower()
    return cleaned.strip(" .,!?:;\"'()[]{}")


def _token_set(text: str) -> set[str]:
    normalized = _normalize_for_compare(text)
    return {token for token in WORD_PATTERN.findall(normalized)}


def _jaccard_similarity(left: str, right: str) -> float:
    left_tokens = _token_set(left)
    right_tokens = _token_set(right)
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0
    union = left_tokens | right_tokens
    if not union:
        return 0.0
    return len(left_tokens & right_tokens) / len(union)


def _word_count(text: str) -> int:
    return len(WORD_PATTERN.findall(normalize_whitespace(text)))


def _is_question_like(text: str) -> bool:
    cleaned = normalize_whitespace(text).lower()
    if not cleaned:
        return False
    if "?" in cleaned:
        return True
    tokens = WORD_PATTERN.findall(cleaned)
    if not tokens:
        return False
    return tokens[0] in QUESTION_STARTERS


def _within_limits(text: str, max_words: int | None, max_chars: int | None) -> bool:
    if max_words and _word_count(text) > max_words:
        return False
    if max_chars and len(text) > max_chars:
        return False
    return True


def _split_by_tokens(text: str, *, max_words: int | None, max_chars: int | None) -> list[str]:
    tokens = normalize_whitespace(text).split()
    if not tokens:
        return []
    if max_words is None and max_chars is None:
        return [" ".join(tokens)]

    parts: list[str] = []
    current: list[str] = []
    for token in tokens:
        candidate = current + [token]
        candidate_text = " ".join(candidate)
        too_long = (max_words and len(candidate) > max_words) or (max_chars and len(candidate_text) > max_chars)
        if too_long and current:
            parts.append(" ".join(current))
            current = [token]
            continue
        current = candidate
    if current:
        parts.append(" ".join(current))
    return parts


def _split_text_by_limits(text: str, *, max_words: int | None, max_chars: int | None) -> list[str]:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    if _within_limits(cleaned, max_words, max_chars):
        return [cleaned]

    sentences = [sentence for sentence in SENTENCE_SPLIT_PATTERN.split(cleaned) if sentence]
    if len(sentences) == 1:
        return _split_by_tokens(cleaned, max_words=max_words, max_chars=max_chars)

    parts: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = normalize_whitespace(f"{current} {sentence}") if current else sentence
        if _within_limits(candidate, max_words, max_chars):
            current = candidate
            continue
        if current:
            parts.append(current)
            current = ""
        if _within_limits(sentence, max_words, max_chars):
            current = sentence
        else:
            parts.extend(_split_by_tokens(sentence, max_words=max_words, max_chars=max_chars))
            current = ""
    if current:
        parts.append(current)
    return parts


def _split_time_range(start_s: float, end_s: float, parts: list[str]) -> list[tuple[float, float]]:
    duration = max(0.01, end_s - start_s)
    weights = [_word_count(part) for part in parts]
    total = sum(weights)
    if total <= 0:
        weights = [1 for _ in parts]
        total = len(parts)
    slices: list[tuple[float, float]] = []
    cursor = start_s
    for idx, weight in enumerate(weights):
        if idx == len(weights) - 1:
            slices.append((cursor, end_s))
            break
        span = duration * (weight / total)
        next_cursor = cursor + span
        slices.append((cursor, next_cursor))
        cursor = next_cursor
    return slices


def _split_parts_by_max_seconds(
    parts: list[str],
    time_slices: list[tuple[float, float]],
    *,
    max_seconds: float | None,
) -> tuple[list[str], list[tuple[float, float]]]:
    if not max_seconds:
        return parts, time_slices

    output_parts: list[str] = []
    output_times: list[tuple[float, float]] = []
    for text, (start_s, end_s) in zip(parts, time_slices):
        duration = max(0.01, end_s - start_s)
        if duration <= max_seconds:
            output_parts.append(text)
            output_times.append((start_s, end_s))
            continue

        target_parts = max(1, int(math.ceil(duration / max_seconds)))
        total_words = _word_count(text)
        target_words = max(1, int(math.ceil(total_words / target_parts))) if total_words else None
        split_parts = _split_by_tokens(text, max_words=target_words, max_chars=None)
        split_times = _split_time_range(start_s, end_s, split_parts)
        output_parts.extend(split_parts)
        output_times.extend(split_times)

    return output_parts, output_times


def _compress_repeated_ngrams(text: str, *, min_n: int = 4, max_n: int = 6) -> str:
    tokens = normalize_whitespace(text).split()
    if len(tokens) < min_n * 2:
        return normalize_whitespace(text)

    def normalize_token(token: str) -> str:
        return re.sub(r"[^A-Za-z0-9']+", "", token).lower()

    normalized = [normalize_token(token) for token in tokens]
    changed = True
    while changed:
        changed = False
        for n in range(max_n, min_n - 1, -1):
            idx = 0
            while idx + 2 * n <= len(normalized):
                if normalized[idx : idx + n] == normalized[idx + n : idx + 2 * n]:
                    del tokens[idx + n : idx + 2 * n]
                    del normalized[idx + n : idx + 2 * n]
                    changed = True
                    continue
                idx += 1
            if changed:
                break
    return normalize_whitespace(" ".join(tokens))


def _parse_captions(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    segments: list[dict[str, object]] = []

    block: list[str] = []

    def flush_block(items: list[str]) -> None:
        if not items:
            return
        timing_index = None
        for idx, line in enumerate(items):
            if "-->" in line:
                timing_index = idx
                break
        if timing_index is None:
            return

        timing_line = items[timing_index]
        match = TIMESTAMP_PATTERN.search(timing_line)
        if not match:
            return

        try:
            start_s = _parse_timecode(match.group("start"))
            end_s = _parse_timecode(match.group("end"))
        except ValueError:
            return

        text_lines = items[timing_index + 1 :]
        cleaned = _clean_caption_text(" ".join(text_lines))
        if not cleaned:
            return
        if end_s <= start_s:
            end_s = start_s + 0.01

        segments.append({"start_s": round(start_s, 3), "end_s": round(end_s, 3), "text": cleaned})

    for raw_line in lines:
        line = raw_line.rstrip("\n")
        if not line.strip():
            flush_block(block)
            block = []
            continue
        if line.strip().upper() == "WEBVTT":
            continue
        if line.strip().startswith(("NOTE", "STYLE")):
            continue
        block.append(line)

    flush_block(block)
    return sorted(segments, key=lambda item: (float(item["start_s"]), float(item["end_s"])))


def _dedup_segments(
    segments: list[dict[str, object]],
    *,
    gap_s: float,
    jaccard_threshold: float,
) -> list[dict[str, object]]:
    if not segments:
        return []

    deduped: list[dict[str, object]] = []
    for segment in segments:
        text = _clean_caption_text(str(segment.get("text", "")))
        if not text:
            continue
        start_s = float(segment.get("start_s", 0.0))
        end_s = float(segment.get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01

        current = {"start_s": round(start_s, 3), "end_s": round(end_s, 3), "text": text}

        if not deduped:
            deduped.append(current)
            continue

        prev = deduped[-1]
        gap = current["start_s"] - float(prev["end_s"])
        if gap > gap_s:
            deduped.append(current)
            continue

        prev_norm = _normalize_for_compare(str(prev["text"]))
        curr_norm = _normalize_for_compare(str(current["text"]))
        if not prev_norm or not curr_norm:
            deduped.append(current)
            continue

        if curr_norm in prev_norm:
            prev["end_s"] = max(float(prev["end_s"]), float(current["end_s"]))
            continue
        if prev_norm in curr_norm:
            prev["text"] = current["text"]
            prev["start_s"] = min(float(prev["start_s"]), float(current["start_s"]))
            prev["end_s"] = max(float(prev["end_s"]), float(current["end_s"]))
            continue

        similarity = _jaccard_similarity(prev_norm, curr_norm)
        if similarity >= jaccard_threshold:
            if len(curr_norm) >= len(prev_norm):
                prev["text"] = current["text"]
            prev["start_s"] = min(float(prev["start_s"]), float(current["start_s"]))
            prev["end_s"] = max(float(prev["end_s"]), float(current["end_s"]))
            continue

        deduped.append(current)

    return deduped


def _stitch_segments(
    segments: list[dict[str, object]],
    *,
    gap_s: float,
    max_overlap_tokens: int,
) -> list[dict[str, object]]:
    if not segments:
        return []

    stitched: list[dict[str, object]] = []
    prev_tokens_lower: list[str] | None = None
    prev_end: float | None = None

    for segment in segments:
        raw_text = _clean_caption_text(str(segment.get("text", "")))
        if not raw_text:
            continue

        boundary_before = bool(segment.get("boundary_before"))
        text_no_cue = _strip_speaker_cue(raw_text)
        tokens = WORD_PATTERN.findall(text_no_cue)
        if not tokens:
            continue
        tokens_lower = [token.lower() for token in tokens]

        start_s = float(segment.get("start_s", 0.0))
        end_s = float(segment.get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01

        overlap = 0
        if prev_tokens_lower and prev_end is not None and not boundary_before:
            gap = start_s - prev_end
            if gap <= gap_s:
                max_k = min(max_overlap_tokens, len(prev_tokens_lower), len(tokens_lower))
                for k in range(max_k, 0, -1):
                    if prev_tokens_lower[-k:] == tokens_lower[:k]:
                        overlap = k
                        break

        new_tokens = tokens[overlap:]
        if not new_tokens:
            if boundary_before:
                stitched.append(
                    {
                        "start_s": round(start_s, 3),
                        "end_s": round(end_s, 3),
                        "text": "",
                        "boundary_before": True,
                    }
                )
            prev_tokens_lower = tokens_lower
            prev_end = end_s
            continue

        text = " ".join(new_tokens)
        stitched.append(
            {
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "text": text,
                "boundary_before": boundary_before,
            }
        )
        prev_tokens_lower = tokens_lower
        prev_end = end_s

    return stitched


def _split_on_speaker_cue(segment: dict[str, object]) -> list[dict[str, object]]:
    text = _clean_caption_text(str(segment.get("text", "")))
    if SPEAKER_CUE not in text:
        cleaned = _strip_speaker_cue(text)
        return [{**segment, "text": cleaned}]

    parts = [
        _strip_speaker_cue(part)
        for part in text.split(SPEAKER_CUE)
        if normalize_whitespace(part)
    ]
    if not parts:
        return []

    starts_with_cue = text.lstrip().startswith(SPEAKER_CUE)
    boundary_hint = bool(segment.get("boundary_before"))
    start_s = float(segment.get("start_s", 0.0))
    end_s = float(segment.get("end_s", start_s + 0.01))
    duration = max(0.01, end_s - start_s)
    step = duration / len(parts)

    output: list[dict[str, object]] = []
    for idx, part in enumerate(parts):
        part_start = start_s + idx * step
        part_end = start_s + (idx + 1) * step
        output.append(
            {
                "start_s": round(part_start, 3),
                "end_s": round(part_end, 3),
                "text": _strip_speaker_cue(part),
                "boundary_before": bool(boundary_hint or idx > 0 or starts_with_cue),
            }
        )
    return output


def _split_segments_on_speaker_cue(segments: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for segment in segments:
        output.extend(_split_on_speaker_cue(segment))
    return output


def _chunk_segments(
    segments: list[dict[str, object]],
    *,
    gap_s: float,
    max_seconds: float | None,
    max_words: int | None,
    max_chars: int | None,
) -> list[dict[str, object]]:
    if not segments:
        return []

    max_seconds = max_seconds if max_seconds and max_seconds > 0 else None
    max_words = max_words if max_words and max_words > 0 else None
    max_chars = max_chars if max_chars and max_chars > 0 else None

    chunks: list[dict[str, object]] = []
    current: dict[str, object] | None = None

    def flush_current() -> None:
        nonlocal current
        if not current:
            return
        current["text"] = _compress_repeated_ngrams(str(current.get("text", "")))
        if current.get("text"):
            chunks.append(current)
        current = None

    for segment in segments:
        if segment.get("boundary_before"):
            flush_current()

        for part in _split_on_speaker_cue(segment):
            boundary_before = bool(part.pop("boundary_before", False))
            text = _strip_speaker_cue(_clean_caption_text(str(part.get("text", ""))))
            if not text:
                continue

            part_start = float(part.get("start_s", 0.0))
            part_end = float(part.get("end_s", part_start + 0.01))
            if part_end <= part_start:
                part_end = part_start + 0.01

            if boundary_before:
                flush_current()

            text_parts = _split_text_by_limits(text, max_words=max_words, max_chars=max_chars)
            time_slices = _split_time_range(part_start, part_end, text_parts)
            text_parts, time_slices = _split_parts_by_max_seconds(
                text_parts, time_slices, max_seconds=max_seconds
            )

            for idx, subtext in enumerate(text_parts):
                sub_start, sub_end = time_slices[idx]
                if current is None:
                    current = {
                        "start_s": round(sub_start, 3),
                        "end_s": round(sub_end, 3),
                        "text": subtext,
                        "turn_boundary": bool(boundary_before),
                    }
                    boundary_before = False
                    continue

                gap = sub_start - float(current["end_s"])
                candidate_text = normalize_whitespace(f"{current['text']} {subtext}")
                candidate_duration = sub_end - float(current["start_s"])
                exceeds_limits = (
                    (max_seconds and candidate_duration > max_seconds)
                    or (max_words and _word_count(candidate_text) > max_words)
                    or (max_chars and len(candidate_text) > max_chars)
                )

                if gap > gap_s or exceeds_limits:
                    flush_current()
                    current = {
                        "start_s": round(sub_start, 3),
                        "end_s": round(sub_end, 3),
                        "text": subtext,
                        "turn_boundary": False,
                    }
                    continue

                current["end_s"] = max(float(current["end_s"]), sub_end)
                current["text"] = candidate_text

    flush_current()
    return chunks


def _parse_whisper_json(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_segments = payload.get("segments", [])
    segments: list[dict[str, object]] = []

    if not isinstance(raw_segments, list):
        return segments

    for item in raw_segments:
        if not isinstance(item, dict):
            continue
        start = item.get("start_s", item.get("start"))
        end = item.get("end_s", item.get("end"))
        text = normalize_whitespace(str(item.get("text", "")))
        if start is None or end is None or not text:
            continue
        try:
            start_s = float(start)
            end_s = float(end)
        except (TypeError, ValueError):
            continue
        if end_s <= start_s:
            end_s = start_s + 0.01
        segments.append({"start_s": round(start_s, 3), "end_s": round(end_s, 3), "text": text})

    return sorted(segments, key=lambda row: (float(row["start_s"]), float(row["end_s"])))


def _clean_whisper_segments(raw_segments: list[dict[str, object]]) -> list[dict[str, object]]:
    cleaned: list[dict[str, object]] = []
    for segment in raw_segments:
        text = normalize_whitespace(str(segment.get("text", "")))
        if not text:
            continue
        start_s = float(segment.get("start_s", 0.0))
        end_s = float(segment.get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01
        cleaned.append(
            {
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "text": _compress_repeated_ngrams(text),
            }
        )
    return cleaned


def _merge_segments_by_gap(segments: list[dict[str, object]], *, gap_s: float) -> list[dict[str, object]]:
    if not segments:
        return []
    merged: list[dict[str, object]] = []
    current = {
        "start_s": float(segments[0].get("start_s", 0.0)),
        "end_s": float(segments[0].get("end_s", 0.0)),
        "text": normalize_whitespace(str(segments[0].get("text", ""))),
    }
    for segment in segments[1:]:
        start_s = float(segment.get("start_s", 0.0))
        end_s = float(segment.get("end_s", start_s + 0.01))
        text = normalize_whitespace(str(segment.get("text", "")))
        if not text:
            continue
        if end_s <= start_s:
            end_s = start_s + 0.01
        gap = start_s - float(current["end_s"])
        if gap <= gap_s:
            current["end_s"] = max(float(current["end_s"]), end_s)
            current["text"] = normalize_whitespace(f"{current['text']} {text}")
            continue
        merged.append(
            {
                "start_s": round(float(current["start_s"]), 3),
                "end_s": round(float(current["end_s"]), 3),
                "text": _compress_repeated_ngrams(str(current["text"])),
            }
        )
        current = {"start_s": start_s, "end_s": end_s, "text": text}
    merged.append(
        {
            "start_s": round(float(current["start_s"]), 3),
            "end_s": round(float(current["end_s"]), 3),
            "text": _compress_repeated_ngrams(str(current["text"])),
        }
    )
    return [item for item in merged if normalize_whitespace(str(item.get("text", "")))]


def _normalize_whisper_segments(
    raw_segments: list[dict[str, object]],
    *,
    merge_gap_s: float,
    turn_gap_s: float,
    max_seconds: float,
    max_words: int,
    max_chars: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    cleaned = _clean_whisper_segments(raw_segments)
    utterances = _merge_segments_by_gap(cleaned, gap_s=merge_gap_s)
    chunks = _chunk_segments(
        utterances,
        gap_s=turn_gap_s,
        max_seconds=max_seconds,
        max_words=max_words,
        max_chars=max_chars,
    )
    return utterances, chunks


def _store_normalize_state(
    state: StateStore,
    *,
    video_id: str,
    source_kind: str,
    input_hash: str,
    transcript_path: Path | None,
    segment_count: int,
    raw_segment_count: int,
    dedup_segment_count: int,
    chunk_count: int,
    status: str,
    error: str,
) -> None:
    transcript_hash = ""
    output_path = ""
    if transcript_path and transcript_path.exists():
        transcript_hash = sha256_file(transcript_path)
        output_path = str(transcript_path)
    state.upsert_normalize_state(
        {
            "video_id": video_id,
            "source_kind": source_kind,
            "input_hash": input_hash,
            "transcript_path": output_path,
            "transcript_hash": transcript_hash,
            "segment_count": segment_count,
            "raw_segment_count": raw_segment_count,
            "dedup_segment_count": dedup_segment_count,
            "chunk_count": chunk_count,
            "status": status,
            "error": error,
        }
    )


def _caption_candidate(state: StateStore, video_id: str) -> tuple[Path, str] | None:
    row = state.get_caption_state(video_id)
    if not row:
        return None
    if not bool(row.get("is_usable")):
        return None
    caption_path = normalize_whitespace(str(row.get("caption_path")))
    if not caption_path:
        return None
    path = Path(caption_path)
    if not path.exists():
        return None
    input_hash = normalize_whitespace(str(row.get("caption_hash"))) or sha256_file(path)
    return path, input_hash


def _whisper_candidate(state: StateStore, video_id: str) -> tuple[Path, str] | None:
    row = state.get_transcribe_state(video_id)
    if not row:
        return None
    if normalize_whitespace(str(row.get("status"))) != "success":
        return None
    transcript_path = normalize_whitespace(str(row.get("transcript_path")))
    if not transcript_path:
        return None
    path = Path(transcript_path)
    if not path.exists():
        return None
    input_hash = normalize_whitespace(str(row.get("transcript_hash"))) or sha256_file(path)
    return path, input_hash


def _diarization_segments_from_rttm(path: Path) -> list[dict[str, object]]:
    segments: list[dict[str, object]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = normalize_whitespace(raw_line)
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8 or parts[0].upper() != "SPEAKER":
            continue
        try:
            start_s = float(parts[3])
            duration_s = float(parts[4])
        except (TypeError, ValueError):
            continue
        end_s = max(start_s + 0.01, start_s + duration_s)
        speaker_id = normalize_whitespace(parts[7])
        if not speaker_id:
            continue
        segments.append(
            {
                "start_s": round(max(0.0, start_s), 3),
                "end_s": round(end_s, 3),
                "speaker_id": speaker_id,
            }
        )
    segments.sort(key=lambda item: (float(item["start_s"]), float(item["end_s"])))
    return segments


def _diarization_segments(paths, video_id: str, diarize_row: dict[str, Any] | None) -> tuple[list[dict[str, object]], str]:
    if not diarize_row:
        return [], ""
    status = normalize_whitespace(str(diarize_row.get("status"))).lower()
    if status not in {"success", "skipped"}:
        return [], ""

    diarization_path = normalize_whitespace(str(diarize_row.get("diarization_path")))
    if not diarization_path:
        return [], ""
    rttm_path = Path(diarization_path)
    if not rttm_path.exists():
        return [], ""

    json_path = paths.diarization_dir / f"{video_id}.json"
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        raw_segments = payload.get("segments", [])
        if isinstance(raw_segments, list):
            parsed: list[dict[str, object]] = []
            for item in raw_segments:
                if not isinstance(item, dict):
                    continue
                try:
                    start_s = float(item.get("start_s", 0.0))
                    end_s = float(item.get("end_s", start_s + 0.01))
                except (TypeError, ValueError):
                    continue
                speaker_id = normalize_whitespace(str(item.get("speaker_id") or item.get("speaker")))
                if not speaker_id:
                    continue
                if end_s <= start_s:
                    end_s = start_s + 0.01
                parsed.append(
                    {
                        "start_s": round(start_s, 3),
                        "end_s": round(end_s, 3),
                        "speaker_id": speaker_id,
                    }
                )
            if parsed:
                parsed.sort(key=lambda item: (float(item["start_s"]), float(item["end_s"])))
                return parsed, normalize_whitespace(str(diarize_row.get("diarization_hash"))) or sha256_file(rttm_path)

    parsed_rttm = _diarization_segments_from_rttm(rttm_path)
    return parsed_rttm, normalize_whitespace(str(diarize_row.get("diarization_hash"))) or sha256_file(rttm_path)


def _overlap_seconds(left_start: float, left_end: float, right_start: float, right_end: float) -> float:
    return max(0.0, min(left_end, right_end) - max(left_start, right_start))


def _label_items_with_diarization(
    items: list[dict[str, object]],
    diarization_segments: list[dict[str, object]],
    *,
    overlap_min: float = 0.0,
) -> list[dict[str, object]]:
    if not items:
        return []
    if not diarization_segments:
        return [dict(item) for item in items]

    labeled: list[dict[str, object]] = []
    for item in items:
        start_s = float(item.get("start_s", 0.0))
        end_s = float(item.get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01
        duration = max(0.01, end_s - start_s)

        overlaps: dict[str, float] = {}
        for segment in diarization_segments:
            overlap = _overlap_seconds(
                start_s,
                end_s,
                float(segment.get("start_s", 0.0)),
                float(segment.get("end_s", 0.0)),
            )
            if overlap <= 0:
                continue
            speaker_id = normalize_whitespace(str(segment.get("speaker_id")))
            if not speaker_id:
                continue
            overlaps[speaker_id] = overlaps.get(speaker_id, 0.0) + overlap

        speaker_id = AMBIG_SPEAKER_ID
        speaker_overlap = 0.0
        if overlaps:
            raw_speaker, overlap_value = max(overlaps.items(), key=lambda entry: entry[1])
            speaker_overlap = overlap_value / duration
            speaker_id = raw_speaker if speaker_overlap >= overlap_min else AMBIG_SPEAKER_ID

        row = dict(item)
        row["speaker_id"] = speaker_id
        row["speaker_overlap"] = round(max(0.0, min(1.0, speaker_overlap)), 3)
        labeled.append(row)
    return labeled


def _split_labeled_item_by_limits(
    item: dict[str, object],
    *,
    max_seconds: float | None,
    max_words: int | None,
    max_chars: int | None,
) -> list[dict[str, object]]:
    text = normalize_whitespace(str(item.get("text", "")))
    if not text:
        return []
    start_s = float(item.get("start_s", 0.0))
    end_s = float(item.get("end_s", start_s + 0.01))
    if end_s <= start_s:
        end_s = start_s + 0.01

    text_parts = _split_text_by_limits(text, max_words=max_words, max_chars=max_chars)
    time_slices = _split_time_range(start_s, end_s, text_parts)
    text_parts, time_slices = _split_parts_by_max_seconds(
        text_parts,
        time_slices,
        max_seconds=max_seconds,
    )
    speaker_id = normalize_whitespace(str(item.get("speaker_id", "")))
    speaker_overlap = float(item.get("speaker_overlap", 0.0))

    output: list[dict[str, object]] = []
    for idx, part_text in enumerate(text_parts):
        part_start, part_end = time_slices[idx]
        output.append(
            {
                "start_s": round(part_start, 3),
                "end_s": round(part_end, 3),
                "text": part_text,
                "speaker_id": speaker_id,
                "speaker_overlap": round(max(0.0, min(1.0, speaker_overlap)), 3),
            }
        )
    return output


def _build_turns_from_labeled_segments(
    labeled_segments: list[dict[str, object]],
    *,
    turn_gap_s: float,
) -> list[dict[str, object]]:
    if not labeled_segments:
        return []

    prepared = sorted(
        [dict(item) for item in labeled_segments],
        key=lambda entry: (float(entry.get("start_s", 0.0)), float(entry.get("end_s", 0.0))),
    )

    turns: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    overlap_weight_sum = 0.0
    duration_sum = 0.0

    def flush_current() -> None:
        nonlocal current, overlap_weight_sum, duration_sum
        if not current:
            return
        text = _compress_repeated_ngrams(str(current.get("text", "")))
        if not text:
            current = None
            overlap_weight_sum = 0.0
            duration_sum = 0.0
            return
        duration = max(0.01, float(current.get("end_s", 0.0)) - float(current.get("start_s", 0.0)))
        if duration_sum <= 0.0:
            duration_sum = duration
        overlap_ratio = overlap_weight_sum / max(duration_sum, 0.01)
        current["text"] = text
        current["speaker_overlap_mean"] = round(max(0.0, min(1.0, overlap_ratio)), 3)
        current["speaker_overlap"] = current["speaker_overlap_mean"]
        current["word_count"] = _word_count(text)
        turns.append(current)
        current = None
        overlap_weight_sum = 0.0
        duration_sum = 0.0

    for item in prepared:
        text = normalize_whitespace(str(item.get("text", "")))
        if not text:
            continue
        start_s = float(item.get("start_s", 0.0))
        end_s = float(item.get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01
        duration = max(0.01, end_s - start_s)
        speaker_id = normalize_whitespace(str(item.get("speaker_id", "")))
        speaker_overlap = max(0.0, min(1.0, float(item.get("speaker_overlap", 0.0))))
        if not speaker_id:
            speaker_id = AMBIG_SPEAKER_ID

        if current is None:
            current = {
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "text": text,
                "speaker_id": speaker_id,
                "speaker_overlap": round(speaker_overlap, 3),
            }
            overlap_weight_sum = speaker_overlap * duration
            duration_sum = duration
            continue

        gap_s = start_s - float(current.get("end_s", 0.0))
        current_speaker = normalize_whitespace(str(current.get("speaker_id", "")))
        candidate_text = normalize_whitespace(f"{current.get('text', '')} {text}")
        speaker_switch = speaker_id != current_speaker
        has_ambig = speaker_id == AMBIG_SPEAKER_ID or current_speaker == AMBIG_SPEAKER_ID
        should_split = gap_s > turn_gap_s or speaker_switch or has_ambig

        if should_split:
            flush_current()
            current = {
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "text": text,
                "speaker_id": speaker_id,
                "speaker_overlap": round(speaker_overlap, 3),
            }
            overlap_weight_sum = speaker_overlap * duration
            duration_sum = duration
            continue

        current["end_s"] = round(max(float(current.get("end_s", end_s)), end_s), 3)
        current["text"] = candidate_text
        duration_sum += duration
        overlap_weight_sum += speaker_overlap * duration
        current_duration = max(0.01, float(current.get("end_s", 0.0)) - float(current.get("start_s", 0.0)))
        current["speaker_overlap"] = round(max(0.0, min(1.0, overlap_weight_sum / current_duration)), 3)

    flush_current()
    return turns


def _derive_speaker_roles(
    turns: list[dict[str, object]],
    *,
    question_penalty_s: float,
) -> tuple[str, list[str], list[dict[str, object]], bool]:
    speaker_totals: dict[str, dict[str, float | int]] = {}
    for turn in turns:
        speaker_id = normalize_whitespace(str(turn.get("speaker_id", "")))
        if not speaker_id or speaker_id == AMBIG_SPEAKER_ID:
            continue
        start_s = float(turn.get("start_s", 0.0))
        end_s = float(turn.get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01
        duration = max(0.01, end_s - start_s)
        text = normalize_whitespace(str(turn.get("text", "")))
        overlap = max(
            0.0,
            min(
                1.0,
                float(turn.get("speaker_overlap_mean", turn.get("speaker_overlap", 0.0))),
            ),
        )
        weighted_duration = duration * overlap if overlap > 0.0 else duration

        bucket = speaker_totals.setdefault(
            speaker_id,
            {"total_time_s": 0.0, "total_words": 0, "question_like_count": 0},
        )
        bucket["total_time_s"] = float(bucket["total_time_s"]) + weighted_duration
        bucket["total_words"] = int(bucket["total_words"]) + _word_count(text)
        if _is_question_like(text):
            bucket["question_like_count"] = int(bucket["question_like_count"]) + 1

    if not speaker_totals:
        return "", [], [], True

    score_by_speaker: dict[str, float] = {}
    for speaker_id, totals in speaker_totals.items():
        score_by_speaker[speaker_id] = float(totals["total_time_s"]) - (
            question_penalty_s * float(totals["question_like_count"])
        )

    speakers = sorted(speaker_totals.keys())
    interviewee_speaker_id = max(speakers, key=lambda speaker: score_by_speaker[speaker])
    if len(speakers) == 2:
        by_time = sorted(speakers, key=lambda speaker: float(speaker_totals[speaker]["total_time_s"]), reverse=True)
        primary = by_time[0]
        secondary = by_time[1]
        if (
            int(speaker_totals[primary]["question_like_count"]) > int(speaker_totals[secondary]["question_like_count"])
            and float(speaker_totals[primary]["total_time_s"]) <= float(speaker_totals[secondary]["total_time_s"]) * 1.4
        ):
            interviewee_speaker_id = secondary

    reporter_speaker_ids = sorted(speaker for speaker in speakers if speaker != interviewee_speaker_id)
    speaker_stats: list[dict[str, object]] = []
    for speaker_id in speakers:
        speaker_stats.append(
            {
                "speaker_id": speaker_id,
                "total_time_s": round(float(speaker_totals[speaker_id]["total_time_s"]), 3),
                "total_words": int(speaker_totals[speaker_id]["total_words"]),
                "question_like_count": int(speaker_totals[speaker_id]["question_like_count"]),
                "role_score": round(score_by_speaker[speaker_id], 3),
                "role_guess": "interviewee" if speaker_id == interviewee_speaker_id else "reporter",
            }
        )

    needs_review = len(speaker_totals) <= 1
    return interviewee_speaker_id, reporter_speaker_ids, speaker_stats, needs_review


def _apply_turn_roles(
    turns: list[dict[str, object]],
    *,
    interviewee_speaker_id: str,
) -> list[dict[str, object]]:
    role_turns: list[dict[str, object]] = []
    for turn in turns:
        speaker_id = normalize_whitespace(str(turn.get("speaker_id", ""))) or AMBIG_SPEAKER_ID
        role = "INTERVIEWEE" if interviewee_speaker_id and speaker_id == interviewee_speaker_id else "REPORTER"
        row = dict(turn)
        row["speaker_id"] = speaker_id
        row["role"] = role
        row["speaker_overlap_mean"] = round(
            max(0.0, min(1.0, float(turn.get("speaker_overlap_mean", turn.get("speaker_overlap", 0.0))))),
            3,
        )
        row["speaker_overlap"] = row["speaker_overlap_mean"]
        row["word_count"] = int(turn.get("word_count", _word_count(normalize_whitespace(str(turn.get("text", "")))))
        )
        role_turns.append(row)
    return role_turns


def _apply_diarization_labels(
    turns: list[dict[str, object]],
    diarization_segments: list[dict[str, object]],
) -> tuple[list[dict[str, object]], str, list[str], list[dict[str, object]], bool]:
    if not turns or not diarization_segments:
        return turns, "", [], [], True

    labeled = _label_items_with_diarization(turns, diarization_segments)
    interviewee_speaker_id, reporter_speaker_ids, speaker_stats, needs_review = _derive_speaker_roles(
        labeled,
        question_penalty_s=4.0,
    )
    return labeled, interviewee_speaker_id, reporter_speaker_ids, speaker_stats, needs_review


def _normalized_path(transcripts_dir: Path, video_id: str) -> Path:
    return transcripts_dir / f"{video_id}.json"


def run(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("normalize", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("normalize")

    try:
        pipeline = config.get("pipeline", {})
        workflow_name = normalize_whitespace(str(pipeline.get("workflow_name", "default"))) or "default"
        transcript_mode = normalize_whitespace(str(pipeline.get("transcript_mode", "prefer_cc"))).lower()
        enable_diarization = parse_bool(pipeline.get("enable_diarization", False))
        dedup_gap_s = float(pipeline.get("cc_dedup_gap_s", 1.0))
        dedup_jaccard = float(pipeline.get("cc_dedup_jaccard", 0.9))
        chunk_gap_s = float(pipeline.get("cc_chunk_gap_s", 1.2))
        overlap_max_tokens = int(pipeline.get("cc_overlap_max_tokens", 32))
        chunk_max_seconds = float(pipeline.get("cc_chunk_max_seconds", 14.0))
        chunk_max_words = int(pipeline.get("cc_chunk_max_words", 90))
        chunk_max_chars = int(pipeline.get("cc_chunk_max_chars", 700))
        whisper_merge_gap_s = float(pipeline.get("whisper_merge_gap_s", 0.45))
        whisper_turn_gap_s = float(pipeline.get("whisper_turn_gap_s", 1.0))
        whisper_chunk_max_seconds = float(pipeline.get("whisper_chunk_max_seconds", 12.0))
        whisper_chunk_max_words = int(pipeline.get("whisper_chunk_max_words", 80))
        whisper_chunk_max_chars = int(pipeline.get("whisper_chunk_max_chars", chunk_max_chars))
        turn_gap_s = float(pipeline.get("turn_gap_s", whisper_turn_gap_s))
        turn_min_overlap = float(
            pipeline.get(
                "turn_min_overlap",
                pipeline.get("diarization_turn_overlap_min", pipeline.get("diarization_overlap_threshold", 0.55)),
            )
        )
        diarization_role_question_penalty_s = float(pipeline.get("diarization_role_question_penalty_s", 4.0))
        selected_ids = selected_video_ids(config)

        inventory = state.fetch_manifest_inventory(eligible_only=True)
        inventory = filter_selected_videos(inventory, selected_ids)
        counters = {
            "videos_total": len(inventory),
            "normalized_cc": 0,
            "normalized_whisper": 0,
            "skipped": 0,
            "failed": 0,
            "raw_segments": 0,
            "dedup_segments": 0,
            "chunks": 0,
            "diarization_labeled": 0,
            "diarization_missing": 0,
        }

        for item in inventory:
            video_id = normalize_whitespace(str(item.get("video_id")))
            if not video_id:
                continue

            output_path = _normalized_path(paths.transcripts_dir, video_id)
            source_kind = ""
            input_hash = ""
            raw_segments: list[dict[str, object]] = []
            deduped_segments: list[dict[str, object]] = []
            chunks: list[dict[str, object]] = []
            utterances: list[dict[str, object]] = []
            normalization_method = ""
            qa_seed_turns: list[dict[str, object]] = []
            error_message = ""

            caption_candidate = _caption_candidate(state, video_id)
            whisper_candidate = _whisper_candidate(state, video_id)
            diarize_row = state.get_diarize_state(video_id) if enable_diarization else None

            try:
                if transcript_mode == "force_whisper":
                    if whisper_candidate:
                        source_kind = "whisper"
                        source_path, input_hash = whisper_candidate
                        raw_segments = _parse_whisper_json(source_path)
                    else:
                        error_message = "whisper transcript unavailable for force_whisper mode"
                elif caption_candidate:
                    source_kind = "cc"
                    source_path, input_hash = caption_candidate
                    raw_segments = _parse_captions(source_path)
                elif whisper_candidate:
                    source_kind = "whisper"
                    source_path, input_hash = whisper_candidate
                    raw_segments = _parse_whisper_json(source_path)
                else:
                    error_message = "no caption or whisper transcript available"
            except Exception as exc:  # pragma: no cover
                error_message = str(exc)

            if error_message:
                _store_normalize_state(
                    state,
                    video_id=video_id,
                    source_kind="missing",
                    input_hash="",
                    transcript_path=None,
                    segment_count=0,
                    raw_segment_count=0,
                    dedup_segment_count=0,
                    chunk_count=0,
                    status="failed",
                    error=error_message,
                )
                counters["failed"] += 1
                logger.warning("normalize[%s] -> failed (%s)", video_id, error_message)
                continue

            if source_kind == "cc":
                cue_split_segments = _split_segments_on_speaker_cue(raw_segments)
                has_speaker_cues = any(bool(item.get("boundary_before")) for item in cue_split_segments)
                stitched_segments = _stitch_segments(
                    cue_split_segments,
                    gap_s=dedup_gap_s,
                    max_overlap_tokens=overlap_max_tokens,
                )
                deduped_segments = _dedup_segments(
                    stitched_segments,
                    gap_s=dedup_gap_s,
                    jaccard_threshold=dedup_jaccard,
                )
                chunks = _chunk_segments(
                    deduped_segments,
                    gap_s=chunk_gap_s,
                    max_seconds=chunk_max_seconds,
                    max_words=chunk_max_words,
                    max_chars=chunk_max_chars,
                )
                utterances = deduped_segments
                qa_seed_turns = chunks
                normalization_method = "cc"
            else:
                whisper_clean_segments = _clean_whisper_segments(raw_segments)
                utterances, qa_seed_turns = _normalize_whisper_segments(
                    whisper_clean_segments,
                    merge_gap_s=whisper_merge_gap_s,
                    turn_gap_s=whisper_turn_gap_s,
                    max_seconds=whisper_chunk_max_seconds,
                    max_words=whisper_chunk_max_words,
                    max_chars=whisper_chunk_max_chars,
                )
                deduped_segments = utterances
                has_speaker_cues = False
                chunks = qa_seed_turns
                normalization_method = "whisper_clean_v1"

            diarization_enabled = False
            interviewee_speaker_id = ""
            reporter_speaker_ids: list[str] = []
            speaker_stats: list[dict[str, object]] = []
            diarization_needs_review = False
            diarization_segments_count = 0
            diarization_hash = ""
            if enable_diarization:
                diar_segments, diarization_hash = _diarization_segments(paths, video_id, diarize_row)
                diarization_segments_count = len(diar_segments)
                if diar_segments:
                    diarization_enabled = True
                    if source_kind == "whisper":
                        labeled_segments = _label_items_with_diarization(
                            _clean_whisper_segments(raw_segments),
                            diar_segments,
                            overlap_min=turn_min_overlap,
                        )
                        qa_seed_turns = _build_turns_from_labeled_segments(
                            labeled_segments,
                            turn_gap_s=turn_gap_s,
                        )
                        interviewee_speaker_id, reporter_speaker_ids, speaker_stats, diarization_needs_review = (
                            _derive_speaker_roles(
                                qa_seed_turns,
                                question_penalty_s=diarization_role_question_penalty_s,
                            )
                        )
                        qa_seed_turns = _apply_turn_roles(
                            qa_seed_turns,
                            interviewee_speaker_id=interviewee_speaker_id,
                        )
                        chunks = qa_seed_turns
                        normalization_method = "whisper_diarized_turns_v1"
                    else:
                        chunks, interviewee_speaker_id, reporter_speaker_ids, speaker_stats, diarization_needs_review = (
                            _apply_diarization_labels(chunks, diar_segments)
                        )
                        qa_seed_turns, _iid2, _rid2, _stats2, _needs2 = _apply_diarization_labels(
                            qa_seed_turns,
                            diar_segments,
                        )
                    counters["diarization_labeled"] += 1
                else:
                    counters["diarization_missing"] += 1

            raw_count = len(raw_segments)
            dedup_count = len(deduped_segments)
            chunk_count = len(chunks)
            counters["raw_segments"] += raw_count
            counters["dedup_segments"] += dedup_count
            counters["chunks"] += chunk_count

            transform_key = (
                f"{input_hash}|{source_kind}|{dedup_gap_s}|{dedup_jaccard}|{chunk_gap_s}"
                f"|{overlap_max_tokens}|{chunk_max_seconds}|{chunk_max_words}|{chunk_max_chars}"
                f"|{transcript_mode}|{whisper_merge_gap_s}|{whisper_turn_gap_s}"
                f"|{whisper_chunk_max_seconds}|{whisper_chunk_max_words}|{whisper_chunk_max_chars}"
                f"|{turn_gap_s}|{turn_min_overlap}|{diarization_role_question_penalty_s}"
                f"|{enable_diarization}|{diarization_hash}|{diarization_segments_count}"
            )
            input_hash = hashlib.sha256(transform_key.encode("utf-8")).hexdigest()

            previous = state.get_normalize_state(video_id)
            if previous and normalize_whitespace(str(previous.get("status"))) == "success":
                unchanged = (
                    normalize_whitespace(str(previous.get("source_kind"))) == source_kind
                    and normalize_whitespace(str(previous.get("input_hash"))) == input_hash
                )
                if unchanged and output_path.exists():
                    current_hash = sha256_file(output_path)
                    if current_hash == normalize_whitespace(str(previous.get("transcript_hash"))):
                        counters["skipped"] += 1
                        _store_normalize_state(
                            state,
                            video_id=video_id,
                            source_kind=source_kind,
                            input_hash=input_hash,
                            transcript_path=output_path,
                            segment_count=int(previous.get("segment_count") or dedup_count),
                            raw_segment_count=int(previous.get("raw_segment_count") or raw_count),
                            dedup_segment_count=int(previous.get("dedup_segment_count") or dedup_count),
                            chunk_count=int(previous.get("chunk_count") or chunk_count),
                            status="success",
                            error="",
                        )
                        logger.info("normalize[%s] -> skipped", video_id)
                        continue

            payload = {
                "video_id": video_id,
                "transcript_source": source_kind,
                "generated_at": utc_now_iso(),
                "normalization_method": normalization_method,
                "has_speaker_cues": has_speaker_cues,
                "raw_segment_count": raw_count,
                "dedup_segment_count": dedup_count,
                "chunk_count": chunk_count,
                "utterances": utterances,
                "qa_seed_turns": qa_seed_turns,
                "diarization_enabled": diarization_enabled,
                "diarization_segments_count": diarization_segments_count,
                "diarization_needs_review": diarization_needs_review,
                "interviewee_speaker_id": interviewee_speaker_id,
                "reporter_speaker_ids": reporter_speaker_ids,
                "speaker_stats": speaker_stats,
                "segments": deduped_segments,
                "chunks": chunks,
                "turns": qa_seed_turns,
            }
            write_json(output_path, payload)
            _store_normalize_state(
                state,
                video_id=video_id,
                source_kind=source_kind,
                input_hash=input_hash,
                transcript_path=output_path,
                segment_count=dedup_count,
                raw_segment_count=raw_count,
                dedup_segment_count=dedup_count,
                chunk_count=chunk_count,
                status="success",
                error="",
            )

            if source_kind == "cc":
                counters["normalized_cc"] += 1
            else:
                counters["normalized_whisper"] += 1
            logger.info("normalize[%s] -> normalized (%s)", video_id, source_kind)

        details = {
            **counters,
            "transcripts_dir": str(paths.transcripts_dir),
            "cc_dedup_gap_s": dedup_gap_s,
            "cc_dedup_jaccard": dedup_jaccard,
            "cc_chunk_gap_s": chunk_gap_s,
            "cc_overlap_max_tokens": overlap_max_tokens,
            "cc_chunk_max_seconds": chunk_max_seconds,
            "cc_chunk_max_words": chunk_max_words,
            "cc_chunk_max_chars": chunk_max_chars,
            "whisper_chunk_max_chars": whisper_chunk_max_chars,
            "turn_gap_s": turn_gap_s,
            "turn_min_overlap": turn_min_overlap,
            "diarization_role_question_penalty_s": diarization_role_question_penalty_s,
            "enable_diarization": enable_diarization,
            "transcript_mode": transcript_mode,
            "workflow_name": workflow_name,
            "selected_video_ids": sorted(selected_ids),
        }
        state.finish_step(run_id, "success", details)
        logger.info("normalize complete: %s", json.dumps(details, sort_keys=True))
        print(json.dumps(details, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # pragma: no cover
        state.finish_step(run_id, "failed", {"error": str(exc)})
        logger.exception("normalize failed")
        return 1
    finally:
        state.close()
