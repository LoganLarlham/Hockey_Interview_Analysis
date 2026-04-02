from __future__ import annotations

import argparse
from pathlib import Path

from .normalize import (
    _chunk_segments,
    _dedup_segments,
    _parse_captions,
    _split_segments_on_speaker_cue,
    _stitch_segments,
)
from .utils import load_project_config, normalize_whitespace, resolve_paths


def _find_caption_file(captions_dir: Path, video_id: str) -> Path | None:
    candidates = list(captions_dir.glob(f"{video_id}*.vtt")) + list(captions_dir.glob(f"{video_id}*.srt"))
    if not candidates:
        return None
    return sorted(candidates)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Quick CC dedup/chunk sanity check")
    parser.add_argument("video_id", help="YouTube video ID")
    parser.add_argument("--config", type=Path, default=Path("config/project.yaml"))
    parser.add_argument("--show", type=int, default=5, help="Number of chunks to print")
    args = parser.parse_args()

    config = load_project_config(args.config)
    paths = resolve_paths(config, args.config)
    pipeline = config.get("pipeline", {})

    dedup_gap_s = float(pipeline.get("cc_dedup_gap_s", 1.0))
    dedup_jaccard = float(pipeline.get("cc_dedup_jaccard", 0.9))
    overlap_max_tokens = int(pipeline.get("cc_overlap_max_tokens", 32))
    chunk_gap_s = float(pipeline.get("cc_chunk_gap_s", 1.2))
    chunk_max_seconds = float(pipeline.get("cc_chunk_max_seconds", 14.0))
    chunk_max_words = int(pipeline.get("cc_chunk_max_words", 90))
    chunk_max_chars = int(pipeline.get("cc_chunk_max_chars", 700))

    caption_path = _find_caption_file(paths.captions_dir, args.video_id)
    if caption_path is None:
        print(f"No caption file found for {args.video_id} in {paths.captions_dir}")
        return 1

    raw_segments = _parse_captions(caption_path)
    cue_split = _split_segments_on_speaker_cue(raw_segments)
    stitched = _stitch_segments(cue_split, gap_s=dedup_gap_s, max_overlap_tokens=overlap_max_tokens)
    deduped = _dedup_segments(stitched, gap_s=dedup_gap_s, jaccard_threshold=dedup_jaccard)
    chunks = _chunk_segments(
        deduped,
        gap_s=chunk_gap_s,
        max_seconds=chunk_max_seconds,
        max_words=chunk_max_words,
        max_chars=chunk_max_chars,
    )

    print(f"caption_file: {caption_path}")
    print(f"raw_segments: {len(raw_segments)}")
    print(f"stitched_segments: {len(stitched)}")
    print(f"dedup_segments: {len(deduped)}")
    print(f"chunks: {len(chunks)}")

    for chunk in chunks[: max(0, args.show)]:
        text = normalize_whitespace(str(chunk.get("text", "")))
        print(f"[{chunk.get('start_s')}-{chunk.get('end_s')}] {text}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
