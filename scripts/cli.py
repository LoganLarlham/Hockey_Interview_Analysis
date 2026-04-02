from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path

from .pipeline import captions, diarize, download_audio, export, manifest, metrics, normalize, report, segment, transcribe


STEP_HANDLERS = {
    "manifest": manifest.run,
    "captions": captions.run,
    "download_audio": download_audio.run,
    "transcribe": transcribe.run,
    "diarize": diarize.run,
    "normalize": normalize.run,
    "segment": segment.run,
    "metrics": metrics.run,
    "export": export.run,
    "report": report.run,
    "sync_site": export.sync_site,
}

PIPELINE_ORDER = [
    "manifest",
    "captions",
    "download_audio",
    "transcribe",
    "diarize",
    "normalize",
    "segment",
    "metrics",
    "export",
    "report",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hockey interview analysis pipeline")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/project.yaml"),
        help="Path to pipeline config YAML",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in STEP_HANDLERS:
        subparsers.add_parser(command)

    subparsers.add_parser("all", help="Run all pipeline phases in order")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = args.config.resolve()

    if args.command == "all":
        context_id = uuid.uuid4().hex
        previous_context = os.environ.get("PIPELINE_CONTEXT_ID")
        os.environ["PIPELINE_CONTEXT_ID"] = context_id
        try:
            for command in PIPELINE_ORDER:
                exit_code = STEP_HANDLERS[command](config_path=config_path)
                if exit_code != 0:
                    return exit_code
            return 0
        finally:
            if previous_context is None:
                os.environ.pop("PIPELINE_CONTEXT_ID", None)
            else:
                os.environ["PIPELINE_CONTEXT_ID"] = previous_context

    return STEP_HANDLERS[args.command](config_path=config_path)


if __name__ == "__main__":
    raise SystemExit(main())
