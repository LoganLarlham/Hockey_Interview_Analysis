from __future__ import annotations

import json
import os
import time
import inspect
import subprocess
import tempfile
import wave
from functools import wraps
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
    utc_now,
)

try:
    import torchaudio  # type: ignore
    if not hasattr(torchaudio, "AudioMetaData"):
        # pyannote.audio <= 3.x references torchaudio.AudioMetaData in annotations.
        # torch/torchaudio 2.10+ dropped this symbol; provide a lightweight shim.
        class _AudioMetaData:  # pragma: no cover
            pass

        torchaudio.AudioMetaData = _AudioMetaData  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["ffmpeg"]  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "get_audio_backend"):
        torchaudio.get_audio_backend = lambda: "ffmpeg"  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend = lambda backend: None  # type: ignore[attr-defined]
except Exception:  # pragma: no cover
    pass


def _patch_hf_hub_auth_kwargs() -> None:
    try:
        import huggingface_hub as hfhub  # type: ignore
    except Exception:  # pragma: no cover
        return

    def _needs_patch(func) -> bool:
        try:
            return "use_auth_token" not in inspect.signature(func).parameters
        except Exception:  # pragma: no cover
            return False

    def _wrap_auth_compat(func):
        @wraps(func)
        def _wrapped(*args, **kwargs):
            if "use_auth_token" in kwargs:
                token_value = kwargs.pop("use_auth_token")
                if "token" not in kwargs:
                    kwargs["token"] = token_value
            return func(*args, **kwargs)

        return _wrapped

    for attr in ("hf_hub_download", "snapshot_download"):
        func = getattr(hfhub, attr, None)
        if callable(func) and _needs_patch(func):
            setattr(hfhub, attr, _wrap_auth_compat(func))


def _patch_torch_checkpoint_loading() -> None:
    try:
        import torch  # type: ignore
    except Exception:  # pragma: no cover
        return

    original_load = getattr(torch, "load", None)
    serialization_load = getattr(getattr(torch, "serialization", None), "load", None)
    if not callable(original_load):  # pragma: no cover
        return
    if getattr(original_load, "_codex_weights_only_patch", False):
        return

    try:
        from torch.torch_version import TorchVersion  # type: ignore

        if hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals([TorchVersion])  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover
        pass

    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    def _wrap_load(func):
        @wraps(func)
        def _load_with_compat(*args, **kwargs):
            # Keep caller intent unless weights-only load fails for legacy checkpoints.
            kwargs.setdefault("weights_only", False)
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                error_text = str(exc)
                retry_allowed = kwargs.get("weights_only", False) is True
                if "Weights only load failed" in error_text and retry_allowed:
                    retry_kwargs = dict(kwargs)
                    retry_kwargs["weights_only"] = False
                    return func(*args, **retry_kwargs)
                raise

        setattr(_load_with_compat, "_codex_weights_only_patch", True)
        return _load_with_compat

    torch.load = _wrap_load(original_load)  # type: ignore[assignment]
    if callable(serialization_load):
        torch.serialization.load = _wrap_load(serialization_load)  # type: ignore[attr-defined]


_patch_hf_hub_auth_kwargs()
_patch_torch_checkpoint_loading()

_PIPELINE_IMPORT_ERROR = ""
try:
    from pyannote.audio import Pipeline
except Exception as exc:  # pragma: no cover
    Pipeline = None
    _PIPELINE_IMPORT_ERROR = str(exc)


def _audio_state_map(state: StateStore) -> dict[str, dict[str, object]]:
    output: dict[str, dict[str, object]] = {}
    for row in state.fetch_audio_states():
        video_id = normalize_whitespace(str(row.get("video_id")))
        if video_id:
            output[video_id] = row
    return output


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


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _store_diarize_state(
    state: StateStore,
    *,
    video_id: str,
    workflow_name: str,
    run_context_id: str,
    audio_path: Path | None,
    audio_hash: str,
    backend: str,
    num_speakers: int,
    diarization_path: Path | None,
    started_at,
    finished_at,
    duration_sec: float,
    status: str,
    error: str,
) -> None:
    output_path = ""
    output_hash = ""
    if diarization_path and diarization_path.exists():
        output_path = str(diarization_path)
        output_hash = sha256_file(diarization_path)
    state.upsert_diarize_state(
        {
            "video_id": video_id,
            "workflow_name": workflow_name,
            "run_context_id": run_context_id,
            "audio_path": str(audio_path) if audio_path and audio_path.exists() else "",
            "audio_hash": audio_hash,
            "backend": backend,
            "num_speakers": num_speakers,
            "diarization_path": output_path,
            "diarization_hash": output_hash,
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_sec": duration_sec,
            "status": status,
            "error": error,
        }
    )


def _build_segments_from_annotation(annotation) -> list[dict[str, object]]:
    segments: list[dict[str, object]] = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        start_s = round(max(0.0, _to_float(getattr(turn, "start", 0.0))), 3)
        end_s = round(max(start_s + 0.01, _to_float(getattr(turn, "end", start_s + 0.01))), 3)
        segments.append(
            {
                "start_s": start_s,
                "end_s": end_s,
                "speaker_id": normalize_whitespace(str(speaker)),
            }
        )
    segments.sort(key=lambda item: (_to_float(item.get("start_s")), _to_float(item.get("end_s"))))
    return segments


def _merge_adjacent_speaker_segments(segments: list[dict[str, object]], *, gap_s: float) -> list[dict[str, object]]:
    if not segments:
        return []
    merged: list[dict[str, object]] = [dict(segments[0])]
    for segment in segments[1:]:
        current = dict(segment)
        previous = merged[-1]
        prev_speaker = normalize_whitespace(str(previous.get("speaker_id")))
        curr_speaker = normalize_whitespace(str(current.get("speaker_id")))
        gap = _to_float(current.get("start_s")) - _to_float(previous.get("end_s"))
        if prev_speaker and prev_speaker == curr_speaker and gap <= gap_s:
            previous["end_s"] = round(
                max(_to_float(previous.get("end_s")), _to_float(current.get("end_s"))),
                3,
            )
            continue
        merged.append(current)
    return merged


def _smooth_aba_segments(segments: list[dict[str, object]], *, max_mid_s: float) -> list[dict[str, object]]:
    if len(segments) < 3:
        return segments
    smoothed = [dict(item) for item in segments]
    for idx in range(1, len(smoothed) - 1):
        left = smoothed[idx - 1]
        middle = smoothed[idx]
        right = smoothed[idx + 1]
        left_speaker = normalize_whitespace(str(left.get("speaker_id")))
        mid_speaker = normalize_whitespace(str(middle.get("speaker_id")))
        right_speaker = normalize_whitespace(str(right.get("speaker_id")))
        mid_duration = max(0.0, _to_float(middle.get("end_s")) - _to_float(middle.get("start_s")))
        if (
            left_speaker
            and right_speaker
            and left_speaker == right_speaker
            and mid_speaker
            and mid_speaker != left_speaker
            and mid_duration <= max_mid_s
        ):
            middle["speaker_id"] = left_speaker
    return smoothed


def _absorb_short_segments(segments: list[dict[str, object]], *, min_segment_s: float) -> list[dict[str, object]]:
    if not segments:
        return []
    working = [dict(item) for item in segments]
    while len(working) > 1:
        relabeled = False
        before_merge_len = len(working)
        for idx, segment in enumerate(working):
            duration = max(0.0, _to_float(segment.get("end_s")) - _to_float(segment.get("start_s")))
            if duration > min_segment_s:
                continue

            left_idx = idx - 1 if idx > 0 else None
            right_idx = idx + 1 if idx + 1 < len(working) else None
            left = working[left_idx] if left_idx is not None else None
            right = working[right_idx] if right_idx is not None else None
            chosen_speaker = ""
            if left and right:
                left_speaker = normalize_whitespace(str(left.get("speaker_id")))
                right_speaker = normalize_whitespace(str(right.get("speaker_id")))
                if left_speaker and left_speaker == right_speaker:
                    chosen_speaker = left_speaker
                else:
                    left_duration = max(0.0, _to_float(left.get("end_s")) - _to_float(left.get("start_s")))
                    right_duration = max(0.0, _to_float(right.get("end_s")) - _to_float(right.get("start_s")))
                    chosen_speaker = left_speaker if left_duration >= right_duration else right_speaker
            elif left:
                chosen_speaker = normalize_whitespace(str(left.get("speaker_id")))
            elif right:
                chosen_speaker = normalize_whitespace(str(right.get("speaker_id")))

            current_speaker = normalize_whitespace(str(segment.get("speaker_id")))
            if chosen_speaker and chosen_speaker != current_speaker:
                segment["speaker_id"] = chosen_speaker
                relabeled = True

        merged = _merge_adjacent_speaker_segments(working, gap_s=0.0)
        merged_changed = len(merged) < before_merge_len
        working = merged
        # Stop when we no longer relabel or merge; prevents endless smoothing loops.
        if not relabeled and not merged_changed:
            break
    return working


def _smooth_diarization_segments(
    segments: list[dict[str, object]],
    *,
    merge_gap_s: float,
    aba_max_mid_s: float,
    min_segment_s: float,
) -> list[dict[str, object]]:
    ordered = sorted(
        [dict(item) for item in segments],
        key=lambda item: (_to_float(item.get("start_s")), _to_float(item.get("end_s"))),
    )
    if not ordered:
        return []
    merged = _merge_adjacent_speaker_segments(ordered, gap_s=merge_gap_s)
    aba_smoothed = _smooth_aba_segments(merged, max_mid_s=aba_max_mid_s)
    aba_merged = _merge_adjacent_speaker_segments(aba_smoothed, gap_s=merge_gap_s)
    absorbed = _absorb_short_segments(aba_merged, min_segment_s=min_segment_s)
    final_segments = _merge_adjacent_speaker_segments(absorbed, gap_s=merge_gap_s)
    for segment in final_segments:
        segment["start_s"] = round(max(0.0, _to_float(segment.get("start_s"))), 3)
        end_s = max(segment["start_s"] + 0.01, _to_float(segment.get("end_s")))
        segment["end_s"] = round(end_s, 3)
        segment["speaker_id"] = normalize_whitespace(str(segment.get("speaker_id")))
    return [segment for segment in final_segments if normalize_whitespace(str(segment.get("speaker_id")))]


def _segments_from_rttm(path: Path) -> list[dict[str, object]]:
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
    return segments


def _write_diarization_json(
    *,
    video_id: str,
    segments: list[dict[str, object]],
    json_path: Path,
    merge_gap_s: float,
    aba_max_mid_s: float,
    min_segment_s: float,
) -> None:
    payload_segments: list[dict[str, object]] = []
    for segment in segments:
        speaker_id = normalize_whitespace(str(segment.get("speaker_id")))
        if not speaker_id:
            continue
        payload_segments.append(
            {
                "start_s": round(_to_float(segment.get("start_s")), 3),
                "end_s": round(_to_float(segment.get("end_s")), 3),
                "speaker_id": speaker_id,
                "speaker": speaker_id,
            }
        )
    payload = {
        "video_id": video_id,
        "smoothing_method": "pyannote_smooth_v1",
        "dia_merge_gap_s": merge_gap_s,
        "dia_aba_max_mid_s": aba_max_mid_s,
        "dia_min_segment_s": min_segment_s,
        "segments": payload_segments,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_diarization_outputs(
    annotation,
    *,
    video_id: str,
    rttm_path: Path,
    json_path: Path,
    merge_gap_s: float,
    aba_max_mid_s: float,
    min_segment_s: float,
) -> None:
    rttm_path.parent.mkdir(parents=True, exist_ok=True)
    with rttm_path.open("w", encoding="utf-8") as handle:
        annotation.write_rttm(handle)
    raw_segments = _build_segments_from_annotation(annotation)
    smoothed_segments = _smooth_diarization_segments(
        raw_segments,
        merge_gap_s=merge_gap_s,
        aba_max_mid_s=aba_max_mid_s,
        min_segment_s=min_segment_s,
    )
    _write_diarization_json(
        video_id=video_id,
        segments=smoothed_segments,
        json_path=json_path,
        merge_gap_s=merge_gap_s,
        aba_max_mid_s=aba_max_mid_s,
        min_segment_s=min_segment_s,
    )


def _decode_audio_for_pyannote(audio_path: Path) -> dict[str, object]:
    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"numpy/torch import failed for audio fallback: {exc}") from exc

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
        temp_wav_path = Path(handle.name)

    try:
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(temp_wav_path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            error_message = completed.stderr.strip() or completed.stdout.strip() or "ffmpeg audio decode failed"
            raise RuntimeError(error_message)

        with wave.open(str(temp_wav_path), "rb") as wav_file:
            sample_rate = int(wav_file.getframerate())
            channels = int(wav_file.getnchannels())
            sample_width = int(wav_file.getsampwidth())
            frame_count = int(wav_file.getnframes())
            frame_bytes = wav_file.readframes(frame_count)

        if sample_width != 2:
            raise RuntimeError(f"unsupported wav sample width for fallback decode: {sample_width}")

        samples = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32)
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        samples = samples / 32768.0
        waveform = torch.from_numpy(samples).unsqueeze(0)
        return {"waveform": waveform, "sample_rate": sample_rate}
    finally:
        try:
            temp_wav_path.unlink(missing_ok=True)
        except Exception:  # pragma: no cover
            pass


def run(config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)

    logger = build_step_logger("diarize", paths.logs_dir)
    state = StateStore(paths.state_db)
    run_id = state.start_step("diarize")

    try:
        pipeline_cfg = config.get("pipeline", {})
        enable_diarization = parse_bool(pipeline_cfg.get("enable_diarization", False))
        workflow_name = normalize_whitespace(str(pipeline_cfg.get("workflow_name", "default"))) or "default"
        backend = normalize_whitespace(str(pipeline_cfg.get("diarization_backend", "pyannote"))).lower() or "pyannote"
        num_speakers = max(1, int(pipeline_cfg.get("diarization_num_speakers", 2)))
        workers = max(1, int(pipeline_cfg.get("diarization_workers", 1)))
        hf_token_env = normalize_whitespace(str(pipeline_cfg.get("hf_token_env", "HF_TOKEN"))) or "HF_TOKEN"
        dia_min_segment_s = max(0.01, float(pipeline_cfg.get("dia_min_segment_s", 0.6)))
        dia_merge_gap_s = max(0.0, float(pipeline_cfg.get("dia_merge_gap_s", 0.2)))
        dia_aba_max_mid_s = max(0.0, float(pipeline_cfg.get("dia_aba_max_mid_s", 0.8)))
        run_context_id = normalize_whitespace(os.environ.get("PIPELINE_CONTEXT_ID"))
        selected_ids = selected_video_ids(config)

        inventory = state.fetch_manifest_inventory(eligible_only=True)
        inventory = filter_selected_videos(inventory, selected_ids)
        audio_by_video = _audio_state_map(state)

        counters = {
            "videos_total": len(inventory),
            "diarized": 0,
            "skipped": 0,
            "failed": 0,
        }

        if not enable_diarization:
            details = {
                **counters,
                "status": "disabled",
                "workflow_name": workflow_name,
                "backend": backend,
                "num_speakers": num_speakers,
                "selected_video_ids": sorted(selected_ids),
                "diarization_dir": str(paths.diarization_dir),
                "dia_min_segment_s": dia_min_segment_s,
                "dia_merge_gap_s": dia_merge_gap_s,
                "dia_aba_max_mid_s": dia_aba_max_mid_s,
            }
            state.finish_step(run_id, "success", details)
            logger.info("diarize skipped (disabled): %s", json.dumps(details, sort_keys=True))
            print(json.dumps(details, indent=2, sort_keys=True))
            return 0

        if backend != "pyannote":
            details = {
                **counters,
                "workflow_name": workflow_name,
                "backend": backend,
                "num_speakers": num_speakers,
                "selected_video_ids": sorted(selected_ids),
                "error": f"unsupported diarization backend: {backend}",
            }
            state.finish_step(run_id, "failed", details)
            logger.error("diarize failed: %s", json.dumps(details, sort_keys=True))
            print(json.dumps(details, indent=2, sort_keys=True))
            return 1

        if Pipeline is None:
            details = {
                **counters,
                "workflow_name": workflow_name,
                "backend": backend,
                "num_speakers": num_speakers,
                "selected_video_ids": sorted(selected_ids),
                "error": _PIPELINE_IMPORT_ERROR or "pyannote.audio is not installed",
            }
            state.finish_step(run_id, "failed", details)
            logger.error("diarize failed: %s", json.dumps(details, sort_keys=True))
            print(json.dumps(details, indent=2, sort_keys=True))
            return 1

        token = normalize_whitespace(os.environ.get(hf_token_env))
        if not token:
            for item in inventory:
                video_id = normalize_whitespace(str(item.get("video_id")))
                if not video_id:
                    continue
                now = utc_now()
                _store_diarize_state(
                    state,
                    video_id=video_id,
                    workflow_name=workflow_name,
                    run_context_id=run_context_id,
                    audio_path=None,
                    audio_hash="",
                    backend=backend,
                    num_speakers=num_speakers,
                    diarization_path=None,
                    started_at=now,
                    finished_at=now,
                    duration_sec=0.0,
                    status="failed",
                    error=f"missing Hugging Face token in env var: {hf_token_env}",
                )
                counters["failed"] += 1
            details = {
                **counters,
                "workflow_name": workflow_name,
                "backend": backend,
                "num_speakers": num_speakers,
                "selected_video_ids": sorted(selected_ids),
                "diarization_dir": str(paths.diarization_dir),
                "dia_min_segment_s": dia_min_segment_s,
                "dia_merge_gap_s": dia_merge_gap_s,
                "dia_aba_max_mid_s": dia_aba_max_mid_s,
                "error": f"missing Hugging Face token in env var: {hf_token_env}",
            }
            state.finish_step(run_id, "failed", details)
            logger.error("diarize failed: %s", json.dumps(details, sort_keys=True))
            print(json.dumps(details, indent=2, sort_keys=True))
            return 1

        try:
            import torch

            torch.set_num_threads(workers)
        except Exception:  # pragma: no cover
            pass

        try:
            diarize_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=token,
            )
        except Exception as exc:  # pragma: no cover
            details = {
                **counters,
                "workflow_name": workflow_name,
                "backend": backend,
                "num_speakers": num_speakers,
                "selected_video_ids": sorted(selected_ids),
                "diarization_dir": str(paths.diarization_dir),
                "dia_min_segment_s": dia_min_segment_s,
                "dia_merge_gap_s": dia_merge_gap_s,
                "dia_aba_max_mid_s": dia_aba_max_mid_s,
                "error": str(exc),
            }
            state.finish_step(run_id, "failed", details)
            logger.error("diarize failed: %s", json.dumps(details, sort_keys=True))
            print(json.dumps(details, indent=2, sort_keys=True))
            return 1

        for item in inventory:
            video_id = normalize_whitespace(str(item.get("video_id")))
            if not video_id:
                continue
            audio_row = audio_by_video.get(video_id, {})
            audio_path = _resolve_audio_path(audio_row, paths.raw_audio_dir, video_id)
            now = utc_now()

            if normalize_whitespace(str(audio_row.get("status"))) != "success" or audio_path is None:
                _store_diarize_state(
                    state,
                    video_id=video_id,
                    workflow_name=workflow_name,
                    run_context_id=run_context_id,
                    audio_path=audio_path,
                    audio_hash="",
                    backend=backend,
                    num_speakers=num_speakers,
                    diarization_path=None,
                    started_at=now,
                    finished_at=now,
                    duration_sec=0.0,
                    status="failed",
                    error="audio not available for diarization",
                )
                counters["failed"] += 1
                logger.warning("diarize[%s] -> failed (audio missing)", video_id)
                continue

            audio_hash = sha256_file(audio_path)
            rttm_path = paths.diarization_dir / f"{video_id}.rttm"
            json_path = paths.diarization_dir / f"{video_id}.json"
            previous = state.get_diarize_state(video_id)
            if previous and normalize_whitespace(str(previous.get("status"))) == "success":
                matches = (
                    normalize_whitespace(str(previous.get("audio_hash"))) == audio_hash
                    and normalize_whitespace(str(previous.get("backend"))).lower() == backend
                    and _to_int(previous.get("num_speakers")) == num_speakers
                    and rttm_path.exists()
                )
                if matches:
                    json_error = ""
                    try:
                        smoothed_segments = _smooth_diarization_segments(
                            _segments_from_rttm(rttm_path),
                            merge_gap_s=dia_merge_gap_s,
                            aba_max_mid_s=dia_aba_max_mid_s,
                            min_segment_s=dia_min_segment_s,
                        )
                        _write_diarization_json(
                            video_id=video_id,
                            segments=smoothed_segments,
                            json_path=json_path,
                            merge_gap_s=dia_merge_gap_s,
                            aba_max_mid_s=dia_aba_max_mid_s,
                            min_segment_s=dia_min_segment_s,
                        )
                    except Exception as exc:  # pragma: no cover
                        json_error = normalize_whitespace(str(exc))
                    _store_diarize_state(
                        state,
                        video_id=video_id,
                        workflow_name=workflow_name,
                        run_context_id=run_context_id,
                        audio_path=audio_path,
                        audio_hash=audio_hash,
                        backend=backend,
                        num_speakers=num_speakers,
                        diarization_path=rttm_path,
                        started_at=now,
                        finished_at=now,
                        duration_sec=0.0,
                        status="skipped",
                        error=json_error,
                    )
                    counters["skipped"] += 1
                    logger.info("diarize[%s] -> skipped", video_id)
                    continue

            started_at = utc_now()
            start_perf = time.perf_counter()
            try:
                try:
                    annotation = diarize_pipeline(str(audio_path), num_speakers=num_speakers)
                except Exception as exc:
                    if "TorchCodec is required for load_with_torchcodec" not in str(exc):
                        raise
                    logger.info("diarize[%s] -> retrying with ffmpeg waveform fallback", video_id)
                    audio_input = _decode_audio_for_pyannote(audio_path)
                    annotation = diarize_pipeline(audio_input, num_speakers=num_speakers)
                _write_diarization_outputs(
                    annotation,
                    video_id=video_id,
                    rttm_path=rttm_path,
                    json_path=json_path,
                    merge_gap_s=dia_merge_gap_s,
                    aba_max_mid_s=dia_aba_max_mid_s,
                    min_segment_s=dia_min_segment_s,
                )
                finished_at = utc_now()
                _store_diarize_state(
                    state,
                    video_id=video_id,
                    workflow_name=workflow_name,
                    run_context_id=run_context_id,
                    audio_path=audio_path,
                    audio_hash=audio_hash,
                    backend=backend,
                    num_speakers=num_speakers,
                    diarization_path=rttm_path,
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_sec=max(0.0, time.perf_counter() - start_perf),
                    status="success",
                    error="",
                )
                counters["diarized"] += 1
                logger.info("diarize[%s] -> diarized", video_id)
            except Exception as exc:  # pragma: no cover
                finished_at = utc_now()
                _store_diarize_state(
                    state,
                    video_id=video_id,
                    workflow_name=workflow_name,
                    run_context_id=run_context_id,
                    audio_path=audio_path,
                    audio_hash=audio_hash,
                    backend=backend,
                    num_speakers=num_speakers,
                    diarization_path=rttm_path if rttm_path.exists() else None,
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_sec=max(0.0, time.perf_counter() - start_perf),
                    status="failed",
                    error=str(exc),
                )
                counters["failed"] += 1
                logger.warning("diarize[%s] -> failed (%s)", video_id, exc)

        details = {
            **counters,
            "workflow_name": workflow_name,
            "backend": backend,
            "num_speakers": num_speakers,
            "workers": workers,
            "selected_video_ids": sorted(selected_ids),
            "diarization_dir": str(paths.diarization_dir),
            "dia_min_segment_s": dia_min_segment_s,
            "dia_merge_gap_s": dia_merge_gap_s,
            "dia_aba_max_mid_s": dia_aba_max_mid_s,
        }
        if counters["failed"] > 0:
            state.finish_step(run_id, "failed", details)
            logger.error("diarize complete with failures: %s", json.dumps(details, sort_keys=True))
            print(json.dumps(details, indent=2, sort_keys=True))
            return 1

        state.finish_step(run_id, "success", details)
        logger.info("diarize complete: %s", json.dumps(details, sort_keys=True))
        print(json.dumps(details, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # pragma: no cover
        state.finish_step(run_id, "failed", {"error": str(exc)})
        logger.exception("diarize failed")
        return 1
    finally:
        state.close()
