from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from .utils import (
    StateStore,
    build_step_logger,
    ensure_directory_layout,
    filter_selected_videos,
    load_project_config,
    load_yaml,
    normalize_whitespace,
    read_json,
    resolve_paths,
    selected_video_ids,
)

try:
    import duckdb
except ModuleNotFoundError:  # pragma: no cover
    duckdb = None


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+")
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
EMBEDDED_QUESTION_REGEX = re.compile(
    r"\b(?:have you|did you|can you|what|why|how|when|where|who)\b[^?]{0,120}\?",
    re.IGNORECASE,
)
EMBEDDED_PROMPT_START_REGEX = re.compile(
    r"(?:^|[.!?])\s*(?:have you|did you|can you|what|why|how|when|where|who)\b",
    re.IGNORECASE,
)

DEFAULT_ANSWER_STARTERS = [
    "yeah",
    "uh",
    "um",
    "i mean",
    "obviously",
    "well",
    "you know",
    "for sure",
    "definitely",
]
INTERROGATIVE_STARTERS = {
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
    "can",
    "did",
    "is",
    "are",
    "was",
    "were",
}


def _duration_seconds(start_s: float, end_s: float) -> float:
    if end_s <= start_s:
        end_s = start_s + 0.01
    return max(0.01, end_s - start_s)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _word_tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def _word_count(text: str) -> int:
    return len(_word_tokens(text))


def _unique_ratio(text: str) -> float:
    tokens = _word_tokens(text)
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def _repetition_ratio(text: str, n: int = 5) -> float:
    tokens = _word_tokens(text)
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[idx : idx + n]) for idx in range(len(tokens) - n + 1)]
    counts = Counter(grams)
    repeats = sum(count - 1 for count in counts.values() if count > 1)
    return repeats / max(len(grams), 1)


def _starts_with_answer_cue(text: str, starters: list[str]) -> bool:
    cleaned = normalize_whitespace(text).lower()
    if not cleaned:
        return False
    return any(cleaned.startswith(prefix) for prefix in starters)


def _merge_segments(segments: list[dict[str, Any]], gap_s: float = 1.2) -> list[dict[str, Any]]:
    if not segments:
        return []
    merged: list[dict[str, Any]] = []
    current = {
        "start_s": float(segments[0].get("start_s", 0.0)),
        "end_s": float(segments[0].get("end_s", 0.0)),
        "text": normalize_whitespace(str(segments[0].get("text", ""))),
    }

    for segment in segments[1:]:
        next_start = float(segment.get("start_s", 0.0))
        next_end = float(segment.get("end_s", next_start))
        next_text = normalize_whitespace(str(segment.get("text", "")))
        if not next_text:
            continue

        gap = max(0.0, next_start - float(current["end_s"]))
        current_words = _word_count(str(current["text"]))
        can_merge = gap <= gap_s and current_words < 20
        if can_merge:
            current["end_s"] = max(float(current["end_s"]), next_end)
            current["text"] = normalize_whitespace(f"{current['text']} {next_text}")
            continue

        merged.append(current)
        current = {"start_s": next_start, "end_s": next_end, "text": next_text}

    merged.append(current)
    return merged


def _contains_name_hint(text: str, interviewee_name: str) -> bool:
    cleaned = normalize_whitespace(text).lower()
    if not cleaned or not interviewee_name:
        return False
    tokens = [token.lower() for token in interviewee_name.split() if len(token) > 2]
    if not tokens:
        return False
    return any(re.search(rf"\b{re.escape(token)}\b", cleaned) for token in tokens)


def _contains_prompt_cue(text: str, cues: list[str]) -> bool:
    cleaned = normalize_whitespace(text).lower()
    if not cleaned:
        return False
    return any(cue in cleaned for cue in cues if cue)


def _starts_with_interrogative(text: str) -> bool:
    tokens = _word_tokens(normalize_whitespace(text).lower())
    if not tokens:
        return False
    return tokens[0] in INTERROGATIVE_STARTERS


def _has_strong_question_text(text: str) -> bool:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return lowered.endswith("?") or _starts_with_interrogative(lowered)


def _name_tokens_from_interviewee_name(interviewee_name: str) -> list[str]:
    tokens = [token for token in _word_tokens(interviewee_name) if len(token) >= 3]
    if len(tokens) <= 2:
        return tokens
    return tokens[:2]


def _contains_name_with_comma(text: str, name_tokens: list[str]) -> bool:
    if not name_tokens:
        return False
    lowered = normalize_whitespace(text).lower()
    for token in name_tokens:
        if re.search(rf"\b{re.escape(token)}\s*,", lowered):
            return True
    return False


def _question_score(
    *,
    text: str,
    word_count: int,
    q_min_words: int,
    prompt_phrases: list[str],
    name_tokens: list[str],
    address_comma_bonus: bool,
    has_structural_follow: bool = False,
) -> tuple[int, list[str]]:
    cleaned = normalize_whitespace(text)
    lowered = cleaned.lower()
    signals: list[str] = []
    base_score = 0
    if lowered.endswith("?"):
        base_score += 1
        signals.append("qmark_end")
    if _starts_with_interrogative(lowered):
        base_score += 1
        signals.append("interrogative_start")
    if _contains_prompt_cue(lowered, prompt_phrases):
        base_score += 1
        signals.append("prompt_phrase")
    if address_comma_bonus and _contains_name_with_comma(lowered, name_tokens):
        base_score += 1
        signals.append("name_comma")
    if has_structural_follow:
        base_score += 1
        signals.append("followed_by_interviewee")
    score = base_score
    if base_score > 0 and word_count >= q_min_words:
        score += 1
        signals.append("min_words")
    return score, signals


def _is_reporter_backchannel(
    turn: dict[str, Any],
    *,
    prompt_phrases: list[str],
    max_words: int,
    max_seconds: float,
) -> bool:
    if normalize_whitespace(str(turn.get("role"))) != "REPORTER":
        return False
    text = normalize_whitespace(str(turn.get("text", "")))
    if not text:
        return False
    words = int(turn.get("word_count", _word_count(text)))
    duration = _duration_seconds(float(turn.get("start_s", 0.0)), float(turn.get("end_s", 0.01)))
    if words > max_words or duration > max_seconds:
        return False
    lowered = text.lower()
    if "?" in lowered:
        return False
    if _starts_with_interrogative(lowered):
        return False
    if _contains_prompt_cue(lowered, prompt_phrases):
        return False
    return True


def _is_reporter_interrupt(
    turn: dict[str, Any],
    *,
    max_words: int,
    max_seconds: float,
    question_threshold: int,
) -> bool:
    if normalize_whitespace(str(turn.get("role"))) != "REPORTER":
        return False
    is_strong_question = int(turn.get("question_score", 0)) >= question_threshold
    if is_strong_question:
        return False
    words = int(turn.get("word_count", _word_count(str(turn.get("text", "")))))
    duration = _duration_seconds(float(turn.get("start_s", 0.0)), float(turn.get("end_s", 0.01)))
    return words <= max_words or duration <= max_seconds


def _find_embedded_question_start(text: str, *, min_prefix_chars: int = 40) -> int | None:
    cleaned = normalize_whitespace(text)
    if len(cleaned) <= min_prefix_chars:
        return None
    search_start = min_prefix_chars
    match = EMBEDDED_QUESTION_REGEX.search(cleaned, pos=search_start)
    if match:
        return match.start()
    prompt_match = EMBEDDED_PROMPT_START_REGEX.search(cleaned, pos=search_start)
    if prompt_match:
        return prompt_match.start()
    question_mark_idx = cleaned.find("?", search_start)
    if question_mark_idx != -1 and question_mark_idx + 1 < len(cleaned):
        return question_mark_idx + 1
    return None


def _find_embedded_question_candidates(text: str, *, min_prefix_chars: int = 40) -> list[int]:
    cleaned = normalize_whitespace(text)
    if len(cleaned) <= min_prefix_chars:
        return []
    candidates: set[int] = set()
    for match in EMBEDDED_QUESTION_REGEX.finditer(cleaned, pos=min_prefix_chars):
        candidates.add(match.start())
    for match in EMBEDDED_PROMPT_START_REGEX.finditer(cleaned, pos=min_prefix_chars):
        candidates.add(match.start())
    for match in re.finditer(r"\?", cleaned[min_prefix_chars:]):
        idx = min_prefix_chars + match.start() + 1
        if idx < len(cleaned):
            candidates.add(idx)
    return sorted(candidates)


def _sentence_midpoint_split_index(text: str) -> int | None:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return None
    midpoint = len(cleaned) // 2
    for match in re.finditer(r"[.!?]\s+", cleaned):
        if abs(match.end() - midpoint) <= len(cleaned) * 0.25:
            return match.end()
    return None


def _choose_long_answer_split(answer_text: str) -> int | None:
    cleaned = normalize_whitespace(answer_text)
    if not cleaned:
        return None
    candidates = _find_embedded_question_candidates(cleaned, min_prefix_chars=max(40, int(len(cleaned) * 0.25)))
    best_idx: int | None = None
    for idx in candidates:
        left = normalize_whitespace(cleaned[:idx])
        right = normalize_whitespace(cleaned[idx:])
        left_words = _word_count(left)
        right_words = _word_count(right)
        if left_words < 40 or left_words > 180:
            continue
        if right_words < 10:
            continue
        if not (_starts_with_interrogative(right) or "?" in right[:120]):
            continue
        if best_idx is None or idx > best_idx:
            best_idx = idx
    if best_idx is not None:
        return best_idx
    return _sentence_midpoint_split_index(cleaned)


def _evaluate_pair_validity(
    answer_text: str,
    *,
    answer_duration_s: float,
    max_answer_words: int,
    max_answer_seconds: float,
    long_answer_unique_ratio_words: int,
    min_unique_ratio: float,
) -> tuple[bool, list[str]]:
    answer_words = _word_count(answer_text)
    unique_ratio = _unique_ratio(answer_text)
    flags: list[str] = []
    if answer_words > max_answer_words:
        flags.append("answer_words_too_high")
    if answer_duration_s > max_answer_seconds:
        flags.append("answer_duration_too_high")
    if unique_ratio < min_unique_ratio and answer_words > long_answer_unique_ratio_words:
        flags.append("answer_low_unique_ratio")
    return len(flags) == 0, flags


def _build_qa_pairs_from_diarization(
    chunks: list[dict[str, Any]],
    *,
    interviewee_speaker_id: str,
    interviewee_name: str,
    overlap_threshold: float,
    structural_follow_gap_s: float,
    reporter_backchannel_max_words: int,
    reporter_backchannel_max_seconds: float,
    reporter_interrupt_max_words: int,
    reporter_interrupt_max_seconds: float,
    q_min_words: int,
    q_score_threshold: int,
    prompt_phrases: list[str],
    q_address_names_from_title: bool,
    q_address_comma_bonus: bool,
    pair_require_question: bool,
    pair_min_answer_words: int,
    pair_max_answer_words: int,
    pair_max_answer_seconds: float,
    long_answer_unique_ratio_words: int,
    min_unique_ratio: float,
) -> tuple[list[dict[str, Any]], bool, int, dict[str, Any]]:
    if not chunks or not interviewee_speaker_id:
        return [], True, 0, {
            "reporter_backchannels_squashed_total": 0,
            "reporter_interrupts_ignored_total": 0,
            "ambig_non_boundary_ignored_total": 0,
            "embedded_question_unattached_tail_warnings": 0,
            "questions_detected_total": 0,
            "avg_question_score": 0.0,
        }

    prompt_phrases = [normalize_whitespace(phrase).lower() for phrase in prompt_phrases if normalize_whitespace(phrase)]
    name_tokens = _name_tokens_from_interviewee_name(interviewee_name) if q_address_names_from_title else []
    raw_turns: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        text = normalize_whitespace(str(chunk.get("text", "")))
        if not text:
            continue
        start_s = float(chunk.get("start_s", 0.0))
        end_s = float(chunk.get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01
        overlap = max(
            0.0,
            min(
                1.0,
                float(chunk.get("speaker_overlap_mean", chunk.get("speaker_overlap", 0.0))),
            ),
        )
        duration_s = _duration_seconds(start_s, end_s)
        speaker_id = normalize_whitespace(str(chunk.get("speaker_id", "")))
        role = normalize_whitespace(str(chunk.get("role", ""))).upper()
        if role not in {"INTERVIEWEE", "REPORTER"}:
            role = "INTERVIEWEE" if speaker_id and speaker_id == interviewee_speaker_id else "REPORTER"
        word_count = _word_count(text)
        raw_turns.append(
            {
                "idx": idx,
                "text": text,
                "start_s": start_s,
                "end_s": end_s,
                "duration_s": duration_s,
                "speaker_id": speaker_id,
                "speaker_overlap_raw": overlap,
                "speaker_overlap": overlap if overlap >= overlap_threshold else overlap * 0.5,
                "word_count": word_count,
                "role": role,
            }
        )

    raw_backchannels = [
        _is_reporter_backchannel(
            turn,
            prompt_phrases=prompt_phrases,
            max_words=reporter_backchannel_max_words,
            max_seconds=reporter_backchannel_max_seconds,
        )
        for turn in raw_turns
    ]

    role_turns: list[dict[str, Any]] = []
    question_scores: list[int] = []
    for idx, turn in enumerate(raw_turns):
        role = normalize_whitespace(str(turn.get("role"))).upper()
        text = normalize_whitespace(str(turn.get("text", "")))
        speaker_id = normalize_whitespace(str(turn.get("speaker_id", "")))
        overlap_raw = float(turn.get("speaker_overlap_raw", 0.0))
        strong_question_text = _has_strong_question_text(text)
        structural_follow = False
        if role == "REPORTER":
            look_ahead = idx + 1
            while look_ahead < len(raw_turns):
                next_turn = raw_turns[look_ahead]
                if raw_backchannels[look_ahead]:
                    look_ahead += 1
                    continue
                next_text = normalize_whitespace(str(next_turn.get("text", "")))
                next_overlap = float(next_turn.get("speaker_overlap_raw", 0.0))
                next_speaker = normalize_whitespace(str(next_turn.get("speaker_id", "")))
                next_is_noise = (next_speaker == "AMBIG" or next_overlap < overlap_threshold) and not _has_strong_question_text(next_text)
                if next_is_noise:
                    look_ahead += 1
                    continue
                if normalize_whitespace(str(next_turn.get("role"))).upper() == "INTERVIEWEE":
                    gap_s = max(0.0, float(next_turn.get("start_s", 0.0)) - float(turn.get("end_s", 0.0)))
                    if gap_s <= structural_follow_gap_s:
                        structural_follow = True
                break
        question_score, question_signals = _question_score(
            text=text,
            word_count=int(turn.get("word_count", 0)),
            q_min_words=q_min_words,
            prompt_phrases=prompt_phrases,
            name_tokens=name_tokens,
            address_comma_bonus=q_address_comma_bonus,
            has_structural_follow=structural_follow,
        )
        is_question = role == "REPORTER" and question_score >= q_score_threshold
        if role == "REPORTER":
            question_scores.append(question_score)
        role_turns.append(
            {
                **turn,
                "question_score": question_score,
                "is_question": is_question,
                "question_signals": question_signals,
                "is_non_boundary_noise": (speaker_id == "AMBIG" or overlap_raw < overlap_threshold)
                and not (strong_question_text or is_question),
            }
        )

    stats: dict[str, Any] = {
        "reporter_backchannels_squashed_total": 0,
        "reporter_interrupts_ignored_total": 0,
        "ambig_non_boundary_ignored_total": 0,
        "embedded_question_unattached_tail_warnings": 0,
        "questions_detected_total": sum(1 for turn in role_turns if turn.get("is_question")),
        "avg_question_score": round(sum(question_scores) / max(len(question_scores), 1), 3) if question_scores else 0.0,
    }

    boundary_turns: list[dict[str, Any]] = []
    for turn in role_turns:
        if bool(turn.get("is_non_boundary_noise")):
            stats["ambig_non_boundary_ignored_total"] += 1
            continue
        if _is_reporter_backchannel(
            turn,
            prompt_phrases=prompt_phrases,
            max_words=reporter_backchannel_max_words,
            max_seconds=reporter_backchannel_max_seconds,
        ):
            stats["reporter_backchannels_squashed_total"] += 1
            if (
                boundary_turns
                and normalize_whitespace(str(boundary_turns[-1].get("role"))) == "REPORTER"
                and bool(boundary_turns[-1].get("is_question"))
            ):
                boundary_turns[-1]["text"] = normalize_whitespace(
                    f"{boundary_turns[-1].get('text', '')} {turn.get('text', '')}"
                )
                boundary_turns[-1]["end_s"] = max(
                    float(boundary_turns[-1].get("end_s", 0.0)),
                    float(turn.get("end_s", 0.0)),
                )
                boundary_turns[-1]["duration_s"] = _duration_seconds(
                    float(boundary_turns[-1].get("start_s", 0.0)),
                    float(boundary_turns[-1].get("end_s", 0.0)),
                )
                boundary_turns[-1]["word_count"] = _word_count(str(boundary_turns[-1].get("text", "")))
            continue
        boundary_turns.append(dict(turn))

    if not boundary_turns:
        return [], True, 0, stats

    def _finalize_pair(
        question_turns: list[dict[str, Any]],
        answer_turns: list[dict[str, Any]],
        carry_question_text: str,
    ) -> tuple[dict[str, Any] | None, str]:
        question_text = normalize_whitespace(
            f"{carry_question_text} {' '.join(str(turn.get('text', '')) for turn in question_turns)}"
        )
        answer_text = normalize_whitespace(" ".join(str(turn.get("text", "")) for turn in answer_turns))
        if not answer_text:
            return None, ""
        start_s = float(answer_turns[0].get("start_s", 0.0))
        end_s = float(answer_turns[-1].get("end_s", start_s + 0.01))
        duration_s = _duration_seconds(start_s, end_s)
        answer_words = _word_count(answer_text)
        pair_is_valid = True
        anomaly_flags: list[str] = []

        if pair_require_question and not question_text:
            pair_is_valid = False
            anomaly_flags.append("missing_question")
        if answer_words < pair_min_answer_words:
            pair_is_valid = False
            anomaly_flags.append("answer_words_too_low")

        valid_range, range_flags = _evaluate_pair_validity(
            answer_text,
            answer_duration_s=duration_s,
            max_answer_words=pair_max_answer_words,
            max_answer_seconds=pair_max_answer_seconds,
            long_answer_unique_ratio_words=long_answer_unique_ratio_words,
            min_unique_ratio=min_unique_ratio,
        )
        if not valid_range:
            pair_is_valid = False
            anomaly_flags.extend(range_flags)

        carry_out = ""
        if answer_words > pair_max_answer_words or duration_s > pair_max_answer_seconds:
            split_idx = _choose_long_answer_split(answer_text)
            if split_idx is not None:
                left = normalize_whitespace(answer_text[:split_idx])
                right = normalize_whitespace(answer_text[split_idx:])
                if left and right:
                    left_words = _word_count(left)
                    ratio = left_words / max(answer_words, 1)
                    end_s = round(start_s + (duration_s * ratio), 3)
                    answer_text = left
                    carry_out = right
                    duration_s = _duration_seconds(start_s, end_s)
                    pair_is_valid, anomaly_flags = _evaluate_pair_validity(
                        answer_text,
                        answer_duration_s=duration_s,
                        max_answer_words=pair_max_answer_words,
                        max_answer_seconds=pair_max_answer_seconds,
                        long_answer_unique_ratio_words=long_answer_unique_ratio_words,
                        min_unique_ratio=min_unique_ratio,
                    )
                    anomaly_flags = ["embedded_question_split", *anomaly_flags]

        prompt_overlap = (
            sum(float(turn.get("speaker_overlap", 0.0)) for turn in question_turns) / max(len(question_turns), 1)
            if question_turns
            else 0.0
        )
        answer_overlap = (
            sum(float(turn.get("speaker_overlap", 0.0)) for turn in answer_turns) / max(len(answer_turns), 1)
            if answer_turns
            else 0.0
        )
        question_strength = 0.0
        if question_turns:
            question_strength = min(
                1.0,
                (
                    sum(int(turn.get("question_score", 0)) for turn in question_turns)
                    / max(len(question_turns), 1)
                )
                / max(q_score_threshold, 1),
            )
        confidence = _clamp(0.4 * prompt_overlap + 0.4 * answer_overlap + 0.2 * question_strength)

        return (
            {
                "question_text": question_text,
                "answer_text": answer_text,
                "start_s": start_s,
                "end_s": end_s,
                "prompt_idxs": [int(turn.get("idx", 0)) for turn in question_turns],
                "answer_idxs": [int(turn.get("idx", 0)) for turn in answer_turns],
                "confidence": round(confidence, 3),
                "pair_is_valid": pair_is_valid,
                "anomaly_flags": sorted(set(anomaly_flags)),
            },
            carry_out,
        )

    pairs: list[dict[str, Any]] = []
    prompt_turns_used = 0
    carry_question_text = ""
    current_question_turns: list[dict[str, Any]] = []
    current_answer_turns: list[dict[str, Any]] = []

    def _flush_current_pair() -> None:
        nonlocal current_question_turns, current_answer_turns, carry_question_text, prompt_turns_used
        if not current_answer_turns:
            current_question_turns = []
            current_answer_turns = []
            return
        pair, carry_out = _finalize_pair(current_question_turns, current_answer_turns, carry_question_text)
        if pair is not None:
            pairs.append(pair)
            prompt_turns_used += len(current_question_turns)
        carry_question_text = carry_out
        current_question_turns = []
        current_answer_turns = []

    for turn in boundary_turns:
        role = normalize_whitespace(str(turn.get("role"))).upper()
        if role == "REPORTER":
            if current_answer_turns:
                if _is_reporter_interrupt(
                    turn,
                    max_words=reporter_interrupt_max_words,
                    max_seconds=reporter_interrupt_max_seconds,
                    question_threshold=q_score_threshold,
                ):
                    stats["reporter_interrupts_ignored_total"] += 1
                    continue
                if bool(turn.get("is_question")):
                    _flush_current_pair()
                    current_question_turns = [turn]
                elif current_question_turns:
                    current_question_turns.append(turn)
                continue
            if bool(turn.get("is_question")):
                current_question_turns.append(turn)
            elif current_question_turns:
                current_question_turns.append(turn)
            continue

        if role == "INTERVIEWEE" and current_question_turns:
            current_answer_turns.append(turn)

    _flush_current_pair()

    if carry_question_text:
        stats["embedded_question_unattached_tail_warnings"] += 1
        if pairs:
            final_flags = [normalize_whitespace(str(flag)) for flag in pairs[-1].get("anomaly_flags", [])]
            final_flags.append("embedded_question_unattached_tail")
            pairs[-1]["anomaly_flags"] = sorted(set(flag for flag in final_flags if flag))

    return pairs, not pairs, prompt_turns_used, stats


def _build_whisper_qa_pairs(
    turns: list[dict[str, Any]],
    *,
    prompt_max_words: int,
    answer_min_words: int,
    prompt_cues: list[str],
    interviewee_name: str,
    answer_starters: list[str],
) -> list[dict[str, Any]]:
    if not turns:
        return []

    # Step 1: assign per-turn role guesses using pause-first structure + relative length.
    role_turns: list[dict[str, Any]] = []
    seed_roles: list[str] = []
    for idx, turn in enumerate(turns):
        text = normalize_whitespace(str(turn.get("text", "")))
        word_count = _word_count(text)
        next_words = _word_count(normalize_whitespace(str(turns[idx + 1].get("text", "")))) if idx + 1 < len(turns) else 0
        seed = "unknown"
        if word_count <= prompt_max_words and next_words >= answer_min_words:
            seed = "reporter"
        elif word_count >= answer_min_words:
            seed = "interviewee"
        elif idx == 0 and word_count <= prompt_max_words:
            seed = "reporter"
        seed_roles.append(seed)

    role_guesses: list[str] = []
    for idx, seed in enumerate(seed_roles):
        if seed != "unknown":
            role_guesses.append(seed)
            continue

        prev_known = ""
        for left_idx in range(idx - 1, -1, -1):
            if seed_roles[left_idx] != "unknown":
                prev_known = seed_roles[left_idx]
                break
        next_known = ""
        for right_idx in range(idx + 1, len(seed_roles)):
            if seed_roles[right_idx] != "unknown":
                next_known = seed_roles[right_idx]
                break

        if prev_known and next_known and prev_known == next_known:
            role_guesses.append(prev_known)
        elif prev_known:
            role_guesses.append(prev_known)
        elif next_known:
            role_guesses.append(next_known)
        else:
            role_guesses.append("reporter" if idx == 0 else "interviewee")

    for idx, turn in enumerate(turns):
        text = normalize_whitespace(str(turn.get("text", "")))
        words = _word_count(text)
        prev_words = _word_count(normalize_whitespace(str(turns[idx - 1].get("text", "")))) if idx > 0 else 0
        next_words = _word_count(normalize_whitespace(str(turns[idx + 1].get("text", "")))) if idx + 1 < len(turns) else 0

        reporter_score = 0.0
        interviewee_score = 0.0

        if words <= prompt_max_words:
            reporter_score += 0.45
        if idx == 0:
            reporter_score += 0.10
        if next_words >= answer_min_words:
            reporter_score += 0.15
        if _contains_name_hint(text, interviewee_name):
            reporter_score += 0.10
        if prompt_cues and _contains_prompt_cue(text, prompt_cues):
            reporter_score += 0.05
        if text.endswith("?"):
            reporter_score += 0.05

        if words >= answer_min_words:
            interviewee_score += 0.45
        if idx > 0 and prev_words <= prompt_max_words:
            interviewee_score += 0.20
        if _starts_with_answer_cue(text, answer_starters):
            interviewee_score += 0.10
        if idx > 0:
            interviewee_score += 0.05

        role_guess = role_guesses[idx]
        margin = reporter_score - interviewee_score if role_guess == "reporter" else interviewee_score - reporter_score
        role_confidence = _clamp(0.5 + (margin / 2.0))

        role_turns.append(
            {
                "idx": idx,
                "text": text,
                "start_s": float(turn.get("start_s", 0.0)),
                "end_s": float(turn.get("end_s", 0.0)),
                "word_count": words,
                "role_guess": role_guess,
                "role_confidence": round(role_confidence, 3),
            }
        )

    # Step 2: pair role-labeled turns into Q/A groups.
    pairs: list[dict[str, Any]] = []
    idx = 0
    while idx < len(role_turns):
        prompt_idxs: list[int] = []
        while idx < len(role_turns) and role_turns[idx].get("role_guess") == "reporter":
            if normalize_whitespace(str(role_turns[idx].get("text", ""))):
                prompt_idxs.append(idx)
            idx += 1

        answer_idxs: list[int] = []
        while idx < len(role_turns) and role_turns[idx].get("role_guess") == "interviewee":
            if prompt_idxs and normalize_whitespace(str(role_turns[idx].get("text", ""))):
                answer_idxs.append(idx)
            idx += 1

        if not prompt_idxs or not answer_idxs:
            continue

        question_text = normalize_whitespace(" ".join(str(role_turns[i].get("text", "")) for i in prompt_idxs))
        answer_text = normalize_whitespace(" ".join(str(role_turns[i].get("text", "")) for i in answer_idxs))
        if not question_text or not answer_text:
            continue

        start_s = float(role_turns[answer_idxs[0]].get("start_s", 0.0))
        end_s = float(role_turns[answer_idxs[-1]].get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01

        question_words = _word_count(question_text)
        answer_words = _word_count(answer_text)
        prompt_size_score = _clamp(prompt_max_words / max(question_words, 1))
        answer_size_score = _clamp(answer_words / max(answer_min_words, 1))
        balance_score = _clamp((answer_words - question_words) / max(answer_min_words, 1))
        boundary_gap = max(
            0.0,
            float(role_turns[answer_idxs[0]].get("start_s", 0.0)) - float(role_turns[prompt_idxs[-1]].get("end_s", 0.0)),
        )
        boundary_score = _clamp(1.0 - (boundary_gap / 6.0))
        role_score = _clamp(
            sum(float(role_turns[i].get("role_confidence", 0.5)) for i in [*prompt_idxs, *answer_idxs])
            / max(len(prompt_idxs) + len(answer_idxs), 1)
        )
        confidence = _clamp(
            0.25 * prompt_size_score
            + 0.30 * answer_size_score
            + 0.20 * balance_score
            + 0.15 * boundary_score
            + 0.10 * role_score
        )

        pairs.append(
            {
                "question_text": question_text,
                "answer_text": answer_text,
                "start_s": start_s,
                "end_s": end_s,
                "prompt_idxs": prompt_idxs,
                "answer_idxs": answer_idxs,
                "confidence": round(confidence, 3),
            }
        )

    return pairs


def _build_qa_pairs(
    chunks: list[dict[str, Any]],
    *,
    prompt_max_words: int,
    answer_min_words: int,
    answer_starters: list[str],
    interviewee_name: str = "",
    allow_monologue: bool = True,
) -> list[dict[str, Any]]:
    if not chunks:
        return []

    word_counts = [_word_count(normalize_whitespace(str(chunk.get("text", "")))) for chunk in chunks]
    prompt_candidate = [
        word_counts[idx] <= prompt_max_words
        and idx + 1 < len(word_counts)
        and word_counts[idx + 1] >= answer_min_words
        for idx in range(len(word_counts))
    ]
    if chunks and interviewee_name and _contains_name_hint(str(chunks[0].get("text", "")), interviewee_name):
        if len(word_counts) > 1:
            prompt_candidate[0] = True
    answer_candidate = []
    for idx, count in enumerate(word_counts):
        if count >= answer_min_words:
            answer_candidate.append(True)
            continue
        if idx > 0 and prompt_candidate[idx - 1]:
            answer_candidate.append(True)
            continue
        if _starts_with_answer_cue(str(chunks[idx].get("text", "")), answer_starters):
            answer_candidate.append(True)
            continue
        answer_candidate.append(False)

    pairs: list[dict[str, Any]] = []
    idx = 0
    while idx < len(chunks):
        prompt_idxs: list[int] = []
        while idx < len(chunks) and prompt_candidate[idx]:
            prompt_idxs.append(idx)
            idx += 1

        answer_idxs: list[int] = []
        while idx < len(chunks) and not prompt_candidate[idx]:
            if answer_candidate[idx] or prompt_idxs:
                answer_idxs.append(idx)
                idx += 1
                continue
            break

        if not answer_idxs and not prompt_idxs and idx < len(chunks):
            answer_idxs.append(idx)
            idx += 1

        if not answer_idxs:
            break

        question_text = normalize_whitespace(" ".join(str(chunks[i].get("text", "")) for i in prompt_idxs))
        answer_text = normalize_whitespace(" ".join(str(chunks[i].get("text", "")) for i in answer_idxs))
        if not answer_text:
            continue

        start_s = float(chunks[answer_idxs[0]].get("start_s", 0.0))
        end_s = float(chunks[answer_idxs[-1]].get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01

        pairs.append(
            {
                "question_text": question_text,
                "answer_text": answer_text,
                "start_s": start_s,
                "end_s": end_s,
                "prompt_idxs": prompt_idxs,
                "answer_idxs": answer_idxs,
            }
        )

    if allow_monologue and not pairs and chunks:
        combined = normalize_whitespace(" ".join(str(chunk.get("text", "")) for chunk in chunks))
        if combined:
            pairs.append(
                {
                    "question_text": "",
                    "answer_text": combined,
                    "start_s": float(chunks[0].get("start_s", 0.0)),
                    "end_s": float(chunks[-1].get("end_s", float(chunks[0].get("start_s", 0.0)))),
                    "prompt_idxs": [],
                    "answer_idxs": list(range(len(chunks))),
                }
            )
    return pairs


def _assign_speaker_roles(chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if not chunks:
        return [], {"interviewee": 0, "reporter": 0}

    turn_index = -1
    turn_order: list[int] = []
    for chunk in chunks:
        if turn_index < 0 or chunk.get("turn_boundary"):
            turn_index += 1
            turn_order.append(turn_index)
        chunk["turn_index"] = turn_index

    turn_word_counts: dict[int, int] = {}
    for chunk in chunks:
        idx = int(chunk.get("turn_index", 0))
        turn_word_counts[idx] = turn_word_counts.get(idx, 0) + _word_count(str(chunk.get("text", "")))

    speaker_by_turn = {turn: idx % 2 for idx, turn in enumerate(turn_order)}
    speaker_totals = {0: 0, 1: 0}
    for turn, speaker in speaker_by_turn.items():
        speaker_totals[speaker] += turn_word_counts.get(turn, 0)

    interviewee_speaker = 0 if speaker_totals[0] >= speaker_totals[1] else 1
    reporter_speaker = 1 - interviewee_speaker

    for chunk in chunks:
        speaker_id = speaker_by_turn.get(int(chunk.get("turn_index", 0)), 0)
        role = "interviewee" if speaker_id == interviewee_speaker else "reporter"
        chunk["speaker_id"] = speaker_id
        chunk["speaker_role"] = role

    return chunks, {"interviewee": speaker_totals[interviewee_speaker], "reporter": speaker_totals[reporter_speaker]}


def _merge_speaker_chunks(chunks: list[dict[str, Any]], gap_s: float) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        text = normalize_whitespace(str(chunk.get("text", "")))
        if not text:
            continue
        role = normalize_whitespace(str(chunk.get("speaker_role", "")))
        start_s = float(chunk.get("start_s", 0.0))
        end_s = float(chunk.get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01

        if not blocks:
            blocks.append(
                {
                    "speaker_role": role,
                    "start_s": start_s,
                    "end_s": end_s,
                    "text": text,
                    "chunk_indices": [idx],
                }
            )
            continue

        prev = blocks[-1]
        gap = start_s - float(prev["end_s"])
        if role and role == prev.get("speaker_role") and gap <= gap_s:
            prev["end_s"] = max(float(prev["end_s"]), end_s)
            prev["text"] = normalize_whitespace(f"{prev['text']} {text}")
            prev["chunk_indices"].append(idx)
            continue

        blocks.append(
            {
                "speaker_role": role,
                "start_s": start_s,
                "end_s": end_s,
                "text": text,
                "chunk_indices": [idx],
            }
        )
    return blocks


def _build_qa_pairs_from_speakers(blocks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    if not blocks:
        return [], True

    if not any(block.get("speaker_role") == "reporter" for block in blocks):
        return [], True

    pairs: list[dict[str, Any]] = []
    idx = 0
    while idx < len(blocks):
        prompt_idxs: list[int] = []
        while idx < len(blocks) and blocks[idx].get("speaker_role") == "reporter":
            prompt_idxs.append(idx)
            idx += 1

        answer_idxs: list[int] = []
        while idx < len(blocks) and blocks[idx].get("speaker_role") == "interviewee":
            answer_idxs.append(idx)
            idx += 1

        if not answer_idxs:
            continue

        question_text = normalize_whitespace(" ".join(blocks[i]["text"] for i in prompt_idxs))
        answer_text = normalize_whitespace(" ".join(blocks[i]["text"] for i in answer_idxs))
        if not question_text or not answer_text:
            continue

        start_s = float(blocks[answer_idxs[0]].get("start_s", 0.0))
        end_s = float(blocks[answer_idxs[-1]].get("end_s", start_s + 0.01))
        if end_s <= start_s:
            end_s = start_s + 0.01

        pairs.append(
            {
                "question_text": question_text,
                "answer_text": answer_text,
                "start_s": start_s,
                "end_s": end_s,
                "prompt_idxs": prompt_idxs,
                "answer_idxs": answer_idxs,
            }
        )

    return pairs, False if pairs else True


def _apply_qa_overrides(video_id: str, answers: list[dict[str, Any]], qa_overrides: dict[str, Any]) -> list[dict[str, Any]]:
    videos = qa_overrides.get("videos", {})
    if not isinstance(videos, dict):
        return answers
    override = videos.get(video_id)
    if not isinstance(override, dict):
        return answers

    if isinstance(override.get("replace_answers"), list):
        replaced: list[dict[str, Any]] = []
        for item in override["replace_answers"]:
            if not isinstance(item, dict):
                continue
            answer_text = normalize_whitespace(str(item.get("answer_text", "")))
            if not answer_text:
                continue
            start_s = float(item.get("start_s", 0.0))
            end_s = float(item.get("end_s", start_s + 0.01))
            if end_s <= start_s:
                end_s = start_s + 0.01
            replaced.append(
                {
                    "question_text": normalize_whitespace(str(item.get("question_text", ""))),
                    "answer_text": answer_text,
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                }
            )
        return replaced

    filtered = list(answers)
    drop_indices = override.get("drop_answer_indices", [])
    if isinstance(drop_indices, list):
        drop_set = {int(item) for item in drop_indices if isinstance(item, (int, float, str)) and str(item).isdigit()}
        filtered = [row for idx, row in enumerate(filtered, start=1) if idx not in drop_set]

    by_index_question = override.get("set_question_by_index", {})
    if isinstance(by_index_question, dict):
        for idx, text in by_index_question.items():
            if str(idx).isdigit():
                row_index = int(idx) - 1
                if 0 <= row_index < len(filtered):
                    filtered[row_index]["question_text"] = normalize_whitespace(str(text))

    by_index_answer = override.get("set_answer_by_index", {})
    if isinstance(by_index_answer, dict):
        for idx, text in by_index_answer.items():
            if str(idx).isdigit():
                row_index = int(idx) - 1
                if 0 <= row_index < len(filtered):
                    filtered[row_index]["answer_text"] = normalize_whitespace(str(text))

    return filtered


def _write_answers_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if duckdb is None:
        raise ModuleNotFoundError("duckdb is required. Install dependencies with: pip install -r requirements.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect()
    try:
        conn.execute(
            """
            CREATE TABLE answers (
                video_id VARCHAR,
                interview_type VARCHAR,
                interviewee_name VARCHAR,
                interview_date DATE,
                transcript_source VARCHAR,
                workflow_name VARCHAR,
                qa_method VARCHAR,
                qa_confidence DOUBLE,
                pair_is_valid BOOLEAN,
                anomaly_flags VARCHAR,
                answer_idx INTEGER,
                start_s DOUBLE,
                end_s DOUBLE,
                question_text VARCHAR,
                answer_text VARCHAR,
                word_count INTEGER,
                unique_ratio DOUBLE,
                speaking_rate_wps DOUBLE
            )
            """
        )
        if rows:
            conn.executemany(
                """
                INSERT INTO answers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    [
                        row["video_id"],
                        row["interview_type"],
                        row["interviewee_name"],
                        row["interview_date"],
                        row["transcript_source"],
                        row.get("workflow_name", ""),
                        row.get("qa_method", ""),
                        float(row.get("qa_confidence", 0.0)),
                        bool(row.get("pair_is_valid", True)),
                        normalize_whitespace(str(row.get("anomaly_flags", ""))),
                        int(row["answer_idx"]),
                        float(row["start_s"]),
                        float(row["end_s"]),
                        row["question_text"],
                        row["answer_text"],
                        int(row["word_count"]),
                        float(row["unique_ratio"]),
                        float(row["speaking_rate_wps"]),
                    ]
                    for row in rows
                ],
            )
        conn.execute(f"COPY answers TO '{path.as_posix()}' (FORMAT PARQUET)")
    finally:
        conn.close()


def _write_debug_turns(path: Path, turns: list[dict[str, Any]]) -> None:
    lines: list[str] = []
    for turn in turns:
        start_s = float(turn.get("start_s", 0.0))
        end_s = float(turn.get("end_s", start_s + 0.01))
        role = normalize_whitespace(str(turn.get("role", turn.get("role_guess", ""))))
        speaker_id = normalize_whitespace(str(turn.get("speaker_id", "")))
        overlap = float(turn.get("speaker_overlap_mean", turn.get("speaker_overlap", 0.0)))
        question_score = float(turn.get("question_score", 0.0))
        text = normalize_whitespace(str(turn.get("text", "")))
        lines.append(
            f"{start_s:.3f} {end_s:.3f} {role} {speaker_id} {overlap:.3f} {question_score:.2f} {text}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_debug_pairs(path: Path, answers: list[dict[str, Any]]) -> None:
    lines: list[str] = []
    for answer in answers:
        lines.append("Q: " + normalize_whitespace(str(answer.get("question_text", ""))))
        lines.append("A: " + normalize_whitespace(str(answer.get("answer_text", ""))))
        lines.append("pair_is_valid: " + str(bool(answer.get("pair_is_valid", True))))
        lines.append("anomaly_flags: " + normalize_whitespace(str(answer.get("anomaly_flags", ""))))
        lines.append("confidence: " + str(answer.get("qa_confidence", answer.get("confidence", 0.0))))
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("segment", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("segment")

    try:
        pipeline = config.get("pipeline", {})
        workflow_name = normalize_whitespace(str(pipeline.get("workflow_name", "default"))) or "default"
        transcript_mode = normalize_whitespace(str(pipeline.get("transcript_mode", "prefer_cc"))).lower()
        selected_ids = selected_video_ids(config)
        prompt_max_words = int(pipeline.get("qa_prompt_max_words", 35))
        answer_min_words = int(pipeline.get("qa_answer_min_words", 45))
        whisper_prompt_max_words = int(pipeline.get("whisper_prompt_max_words", 45))
        whisper_answer_min_words = int(pipeline.get("whisper_answer_min_words", 35))
        whisper_prompt_cues = pipeline.get("whisper_prompt_cues") or []
        if not isinstance(whisper_prompt_cues, list):
            whisper_prompt_cues = []
        whisper_prompt_cues = [normalize_whitespace(str(item)).lower() for item in whisper_prompt_cues if str(item).strip()]
        qa_confidence_min = float(pipeline.get("qa_confidence_min", 0.55))
        diar_overlap_threshold = float(
            pipeline.get("turn_min_overlap", pipeline.get("diarization_overlap_threshold", 0.35))
        )
        turn_gap_s = float(pipeline.get("turn_gap_s", pipeline.get("whisper_turn_gap_s", 0.9)))
        reporter_backchannel_max_words = int(pipeline.get("reporter_backchannel_max_words", 6))
        reporter_backchannel_max_seconds = float(pipeline.get("reporter_backchannel_max_s", 1.0))
        reporter_interrupt_max_words = int(pipeline.get("reporter_interrupt_max_words", 4))
        reporter_interrupt_max_seconds = float(pipeline.get("reporter_interrupt_max_s", 1.0))
        q_min_words = int(pipeline.get("q_min_words", 6))
        q_score_threshold = int(pipeline.get("q_score_threshold", 2))
        q_structural_follow_gap_s = float(pipeline.get("q_structural_follow_gap_s", 1.2))
        q_prompt_phrases = pipeline.get("q_prompt_phrases") or []
        if not isinstance(q_prompt_phrases, list):
            q_prompt_phrases = []
        q_prompt_phrases = [normalize_whitespace(str(item)).lower() for item in q_prompt_phrases if str(item).strip()]
        q_address_names_from_title = bool(pipeline.get("q_address_names_from_title", True))
        q_address_comma_bonus = bool(pipeline.get("q_address_comma_bonus", True))
        pair_require_question = bool(pipeline.get("pair_require_question", True))
        pair_min_answer_words = int(pipeline.get("pair_min_answer_words", 25))
        anomaly_max_answer_words = int(pipeline.get("pair_max_answer_words", pipeline.get("qa_anomaly_max_answer_words", 220)))
        anomaly_max_answer_seconds = float(
            pipeline.get("pair_max_answer_s", pipeline.get("qa_anomaly_max_answer_seconds", 80.0))
        )
        anomaly_long_answer_words = int(pipeline.get("qa_anomaly_long_answer_words", 120))
        anomaly_min_unique_ratio = float(pipeline.get("qa_anomaly_min_unique_ratio", 0.55))
        quality_min_score = float(pipeline.get("quality_min_score", 0.5))
        needs_review_quality_min = float(pipeline.get("needs_review_quality_min", max(quality_min_score, 0.6)))
        needs_review_invalid_pairs = int(pipeline.get("needs_review_invalid_pairs", 2))
        needs_review_invalid_rate = float(pipeline.get("needs_review_invalid_rate", 0.25))
        answer_starters = pipeline.get("qa_answer_starters") or DEFAULT_ANSWER_STARTERS
        if not isinstance(answer_starters, list):
            answer_starters = DEFAULT_ANSWER_STARTERS
        answer_starters = [normalize_whitespace(str(item)).lower() for item in answer_starters if str(item).strip()]

        qa_overrides = load_yaml(paths.qa_overrides) if paths.qa_overrides.exists() else {"videos": {}}
        manifest_inventory = state.fetch_manifest_inventory(eligible_only=True)
        manifest_inventory = filter_selected_videos(manifest_inventory, selected_ids)
        manifest_rows = {row["video_id"]: row for row in manifest_inventory}
        normalize_rows = {row["video_id"]: row for row in state.fetch_normalize_states()}

        answers_rows: list[dict[str, Any]] = []
        per_video_outputs: dict[str, dict[str, Any]] = {}
        failed = 0
        total_pairs = 0
        total_chunks = 0
        total_invalid_pairs = 0
        total_backchannels_squashed = 0
        total_interrupts_ignored = 0
        total_ambig_non_boundary_ignored = 0
        total_unattached_tail_warnings = 0
        total_questions_detected = 0
        question_score_values: list[float] = []

        for video_id, meta in manifest_rows.items():
            normalize_row = normalize_rows.get(video_id, {})
            if normalize_whitespace(str(normalize_row.get("status"))) != "success":
                failed += 1
                continue
            transcript_path = normalize_whitespace(str(normalize_row.get("transcript_path")))
            if not transcript_path:
                failed += 1
                continue
            path = Path(transcript_path)
            if not path.exists():
                failed += 1
                continue

            payload = read_json(path)
            chunks = payload.get("chunks", [])
            if not isinstance(chunks, list) or not chunks:
                segments = payload.get("segments", [])
                if not isinstance(segments, list):
                    segments = []
                chunks = _merge_segments([item for item in segments if isinstance(item, dict)])
            chunks = [chunk for chunk in chunks if isinstance(chunk, dict)]
            has_speaker_cues = bool(payload.get("has_speaker_cues"))
            normalization_method = normalize_whitespace(str(payload.get("normalization_method")))
            qa_turns = payload.get("turns", payload.get("qa_seed_turns", chunks))
            if not isinstance(qa_turns, list):
                qa_turns = chunks
            qa_turns = [turn for turn in qa_turns if isinstance(turn, dict)]

            monologue = False
            prompt_chunk_count = 0
            qa_method = "cc_heuristic_v1"
            segmentation_stats = {
                "reporter_backchannels_squashed_total": 0,
                "reporter_interrupts_ignored_total": 0,
                "ambig_non_boundary_ignored_total": 0,
                "embedded_question_unattached_tail_warnings": 0,
                "questions_detected_total": 0,
                "avg_question_score": 0.0,
            }
            transcript_source = normalize_whitespace(str(payload.get("transcript_source"))) or normalize_whitespace(
                str(normalize_row.get("source_kind"))
            )
            diarization_enabled = bool(payload.get("diarization_enabled"))
            interviewee_speaker_id = normalize_whitespace(str(payload.get("interviewee_speaker_id")))
            reporter_speaker_ids = payload.get("reporter_speaker_ids", [])
            has_diarization_roles = bool(diarization_enabled and interviewee_speaker_id and isinstance(reporter_speaker_ids, list))

            if has_diarization_roles:
                qa_method = "diarization_role_v1"
                pairs, monologue, prompt_chunk_count, segmentation_stats = _build_qa_pairs_from_diarization(
                    qa_turns,
                    interviewee_speaker_id=interviewee_speaker_id,
                    interviewee_name=normalize_whitespace(str(meta.get("interviewee_name"))),
                    overlap_threshold=diar_overlap_threshold,
                    structural_follow_gap_s=q_structural_follow_gap_s,
                    reporter_backchannel_max_words=reporter_backchannel_max_words,
                    reporter_backchannel_max_seconds=reporter_backchannel_max_seconds,
                    reporter_interrupt_max_words=reporter_interrupt_max_words,
                    reporter_interrupt_max_seconds=reporter_interrupt_max_seconds,
                    q_min_words=q_min_words,
                    q_score_threshold=q_score_threshold,
                    prompt_phrases=q_prompt_phrases,
                    q_address_names_from_title=q_address_names_from_title,
                    q_address_comma_bonus=q_address_comma_bonus,
                    pair_require_question=pair_require_question,
                    pair_min_answer_words=pair_min_answer_words,
                    pair_max_answer_words=anomaly_max_answer_words,
                    pair_max_answer_seconds=anomaly_max_answer_seconds,
                    long_answer_unique_ratio_words=anomaly_long_answer_words,
                    min_unique_ratio=anomaly_min_unique_ratio,
                )
                chunks = qa_turns
            elif normalization_method == "whisper_clean_v1" or transcript_source == "whisper":
                qa_method = "whisper_heuristic_v1"
                whisper_turns = qa_turns
                pairs = _build_whisper_qa_pairs(
                    whisper_turns,
                    prompt_max_words=whisper_prompt_max_words,
                    answer_min_words=whisper_answer_min_words,
                    prompt_cues=whisper_prompt_cues,
                    interviewee_name=normalize_whitespace(str(meta.get("interviewee_name"))),
                    answer_starters=answer_starters,
                )
                monologue = not pairs
                prompt_chunk_count = sum(
                    len(pair.get("prompt_idxs", []))
                    for pair in pairs
                )
                chunks = whisper_turns
            elif has_speaker_cues and chunks:
                qa_method = "cc_turn_alternation"
                labeled_chunks, _speaker_totals = _assign_speaker_roles(chunks)
                turn_merge_gap = float(pipeline.get("qa_turn_merge_gap_s", pipeline.get("cc_chunk_gap_s", 1.2)))
                speaker_blocks = _merge_speaker_chunks(labeled_chunks, gap_s=turn_merge_gap)
                pairs, monologue = _build_qa_pairs_from_speakers(speaker_blocks)
                chunks = labeled_chunks
                prompt_chunk_count = sum(1 for item in chunks if item.get("speaker_role") == "reporter")
            else:
                pairs = _build_qa_pairs(
                    chunks,
                    prompt_max_words=prompt_max_words,
                    answer_min_words=answer_min_words,
                    answer_starters=answer_starters,
                    interviewee_name=normalize_whitespace(str(meta.get("interviewee_name"))),
                    allow_monologue=False,
                )
                pairs = [pair for pair in pairs if normalize_whitespace(str(pair.get("question_text", "")))]
                monologue = not pairs
                prompt_chunk_count = sum(len(item.get("prompt_idxs", [])) for item in pairs)
            answers = [
                {
                    "question_text": pair["question_text"],
                    "answer_text": pair["answer_text"],
                    "start_s": pair["start_s"],
                    "end_s": pair["end_s"],
                    "prompt_idxs": pair.get("prompt_idxs", []),
                    "answer_idxs": pair.get("answer_idxs", []),
                    "confidence": pair.get("confidence"),
                    "pair_is_valid": bool(pair.get("pair_is_valid", True)),
                    "anomaly_flags": pair.get("anomaly_flags", []),
                }
                for pair in pairs
            ]
            answers = _apply_qa_overrides(video_id, answers, qa_overrides)
            if answers and monologue:
                monologue = False
            cleaned_answers: list[dict[str, Any]] = []

            chunk_count = len(chunks)
            total_chunks += chunk_count

            for idx, answer in enumerate(answers, start=1):
                answer_text = normalize_whitespace(str(answer.get("answer_text", "")))
                if not answer_text:
                    continue
                start_s = float(answer.get("start_s", 0.0))
                end_s = float(answer.get("end_s", start_s + 0.01))
                if end_s <= start_s:
                    end_s = start_s + 0.01
                duration = max(0.01, end_s - start_s)
                word_count = _word_count(answer_text)
                unique_ratio = _unique_ratio(answer_text)
                speaking_rate = word_count / duration
                question_text = normalize_whitespace(str(answer.get("question_text", "")))
                anomaly_flags = [
                    normalize_whitespace(str(flag))
                    for flag in answer.get("anomaly_flags", [])
                    if normalize_whitespace(str(flag))
                ]
                pair_is_valid = bool(answer.get("pair_is_valid", True))
                if pair_require_question and not question_text:
                    pair_is_valid = False
                    anomaly_flags.append("missing_question")
                if word_count < pair_min_answer_words:
                    pair_is_valid = False
                    anomaly_flags.append("answer_words_too_low")
                anomaly_flags = sorted(set(anomaly_flags))

                row = {
                    "video_id": video_id,
                    "interview_type": normalize_whitespace(str(meta.get("interview_type"))),
                    "interviewee_name": normalize_whitespace(str(meta.get("interviewee_name"))),
                    "interview_date": normalize_whitespace(str(meta.get("interview_date"))),
                    "transcript_source": transcript_source,
                    "workflow_name": workflow_name,
                    "qa_method": qa_method,
                    "qa_confidence": round(float(answer.get("confidence", 0.0)), 3),
                    "pair_is_valid": pair_is_valid,
                    "anomaly_flags": ",".join(anomaly_flags),
                    "answer_idx": idx,
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                    "question_text": question_text,
                    "answer_text": answer_text,
                    "word_count": word_count,
                    "unique_ratio": round(unique_ratio, 6),
                    "speaking_rate_wps": round(speaking_rate, 6),
                }
                cleaned_answers.append(row)
                answers_rows.append(row)

            qa_pairs = len(cleaned_answers)
            total_pairs += qa_pairs
            prompt_word_total = sum(_word_count(str(item.get("question_text", ""))) for item in cleaned_answers)
            answer_word_total = sum(int(item.get("word_count", 0)) for item in cleaned_answers)
            invalid_pairs = sum(1 for item in cleaned_answers if not bool(item.get("pair_is_valid", True)))
            total_invalid_pairs += invalid_pairs
            total_backchannels_squashed += int(segmentation_stats.get("reporter_backchannels_squashed_total", 0))
            total_interrupts_ignored += int(segmentation_stats.get("reporter_interrupts_ignored_total", 0))
            total_ambig_non_boundary_ignored += int(segmentation_stats.get("ambig_non_boundary_ignored_total", 0))
            total_unattached_tail_warnings += int(
                segmentation_stats.get("embedded_question_unattached_tail_warnings", 0)
            )
            total_questions_detected += int(segmentation_stats.get("questions_detected_total", 0))
            if has_diarization_roles and segmentation_stats.get("avg_question_score") is not None:
                question_score_values.append(float(segmentation_stats.get("avg_question_score", 0.0)))
            avg_answer_words = answer_word_total / qa_pairs if qa_pairs else 0.0
            prompt_ratio = prompt_chunk_count / max(chunk_count, 1)
            answer_to_prompt_ratio = answer_word_total / max(prompt_word_total, 1)
            repetition_ratio = _repetition_ratio(
                " ".join(str(item.get("answer_text", "")) for item in cleaned_answers)
            )
            confidence_avg = (
                sum(float(item.get("qa_confidence", 0.0)) for item in cleaned_answers) / qa_pairs if qa_pairs else 0.0
            )
            single_empty_prompt = qa_pairs == 1 and not normalize_whitespace(
                str(cleaned_answers[0].get("question_text", "")) if cleaned_answers else ""
            )
            quality_score = 1.0
            if qa_pairs == 0:
                quality_score = 0.0
            if single_empty_prompt:
                quality_score -= 0.4
            if avg_answer_words > 400:
                quality_score -= 0.3
            if repetition_ratio > 0.15:
                quality_score -= 0.3
            if chunk_count < 4:
                quality_score -= 0.2
            if qa_pairs > 40:
                quality_score -= 0.3
            if avg_answer_words < 20:
                quality_score -= 0.2
            if prompt_ratio < 0.05 or prompt_ratio > 0.7:
                quality_score -= 0.2
            if answer_to_prompt_ratio < 2.0:
                quality_score -= 0.2
            if confidence_avg < qa_confidence_min:
                quality_score -= 0.2
            if invalid_pairs > 0:
                quality_score -= 0.25
            if monologue:
                quality_score = 0.0
            quality_score = max(0.0, min(1.0, quality_score))
            invalid_rate = invalid_pairs / qa_pairs if qa_pairs else 1.0
            needs_review = (
                monologue
                or quality_score < needs_review_quality_min
                or invalid_pairs >= needs_review_invalid_pairs
                or (qa_pairs > 0 and invalid_rate > needs_review_invalid_rate)
            )

            state.upsert_segment_state(
                {
                    "video_id": video_id,
                    "chunk_count": chunk_count,
                    "qa_pairs": qa_pairs,
                    "answer_rows": len(cleaned_answers),
                    "prompt_word_count": prompt_word_total,
                    "answer_word_count": answer_word_total,
                    "quality_score": quality_score,
                    "needs_review": needs_review,
                    "monologue": monologue,
                    "status": "success",
                    "error": "",
                }
            )

            per_video_outputs[video_id] = {
                "video_id": video_id,
                "transcript_source": transcript_source,
                "qa_method": qa_method,
                "answer_count": len(cleaned_answers),
                "invalid_pairs": invalid_pairs,
                "invalid_rate": round(invalid_rate, 3),
                "needs_review": needs_review,
                "monologue": monologue,
                "quality_score": quality_score,
                "confidence_avg": round(confidence_avg, 3),
                "segmentation_stats": segmentation_stats,
                "answers": cleaned_answers,
            }

            _write_debug_turns(paths.exports_debug_dir / f"{video_id}_turns.txt", qa_turns)
            _write_debug_pairs(paths.exports_debug_dir / f"{video_id}_qa.txt", cleaned_answers)

        _write_answers_parquet(paths.processed_answers, answers_rows)

        details = {
            "videos_total": len(manifest_rows),
            "videos_segmented": sum(1 for item in per_video_outputs.values() if item.get("answer_count", 0) > 0),
            "videos_failed": failed,
            "answers_rows": len(answers_rows),
            "answers_parquet": str(paths.processed_answers),
            "qa_pairs": total_pairs,
            "invalid_pairs": total_invalid_pairs,
            "chunks_total": total_chunks,
            "reporter_backchannels_squashed_total": total_backchannels_squashed,
            "reporter_interrupts_ignored_total": total_interrupts_ignored,
            "ambig_non_boundary_ignored_total": total_ambig_non_boundary_ignored,
            "embedded_question_unattached_tail_warnings": total_unattached_tail_warnings,
            "questions_detected_total": total_questions_detected,
            "avg_question_score": (
                round(sum(question_score_values) / len(question_score_values), 3)
                if question_score_values
                else 0.0
            ),
            "qa_prompt_max_words": prompt_max_words,
            "qa_answer_min_words": answer_min_words,
            "qa_confidence_min": qa_confidence_min,
            "turn_gap_s": turn_gap_s,
            "turn_min_overlap": diar_overlap_threshold,
            "reporter_backchannel_max_words": reporter_backchannel_max_words,
            "reporter_backchannel_max_s": reporter_backchannel_max_seconds,
            "reporter_interrupt_max_words": reporter_interrupt_max_words,
            "reporter_interrupt_max_s": reporter_interrupt_max_seconds,
            "q_min_words": q_min_words,
            "q_score_threshold": q_score_threshold,
            "q_structural_follow_gap_s": q_structural_follow_gap_s,
            "q_prompt_phrases": q_prompt_phrases,
            "q_address_names_from_title": q_address_names_from_title,
            "q_address_comma_bonus": q_address_comma_bonus,
            "pair_require_question": pair_require_question,
            "pair_min_answer_words": pair_min_answer_words,
            "qa_anomaly_max_answer_words": anomaly_max_answer_words,
            "qa_anomaly_max_answer_seconds": anomaly_max_answer_seconds,
            "qa_anomaly_long_answer_words": anomaly_long_answer_words,
            "qa_anomaly_min_unique_ratio": anomaly_min_unique_ratio,
            "needs_review_quality_min": needs_review_quality_min,
            "needs_review_invalid_pairs": needs_review_invalid_pairs,
            "needs_review_invalid_rate": needs_review_invalid_rate,
            "workflow_name": workflow_name,
            "transcript_mode": transcript_mode,
            "selected_video_ids": sorted(selected_ids),
        }
        state.finish_step(run_id, "success", details)
        logger.info("segment complete: %s", details)
        print(details)
        return 0
    except Exception as exc:  # pragma: no cover
        state.finish_step(run_id, "failed", {"error": str(exc)})
        logger.exception("segment failed")
        return 1
    finally:
        state.close()
