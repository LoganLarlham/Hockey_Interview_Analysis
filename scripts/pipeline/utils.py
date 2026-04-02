from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import logging
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import duckdb
except ModuleNotFoundError:  # pragma: no cover
    duckdb = None


@dataclass(frozen=True)
class ProjectPaths:
    repo_root: Path
    regex_config: Path
    manifest_csv: Path
    title_overrides: Path
    qa_overrides: Path
    state_db: Path
    logs_dir: Path
    captions_dir: Path
    raw_audio_dir: Path
    transcripts_dir: Path
    processed_answers: Path
    processed_metrics: Path
    exports_metrics: Path
    exports_index: Path
    exports_answers_dir: Path
    exports_report_json: Path
    exports_report_md: Path
    diarization_dir: Path
    exports_debug_dir: Path


def utc_now() -> dt.datetime:
    return dt.datetime.now(tz=dt.timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat(timespec="seconds")


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "PyYAML is required. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def load_project_config(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    if "playlist" not in config or "url" not in config["playlist"]:
        raise ValueError("project.yaml must include playlist.url")
    return config


def _resolve_path(repo_root: Path, raw_value: str | None, key_name: str) -> Path:
    if not raw_value:
        raise ValueError(f"paths.{key_name} is required")
    path = Path(raw_value)
    if not path.is_absolute():
        path = (repo_root / path).resolve()
    return path


def _default_paths_map(pipeline: dict[str, Any]) -> dict[str, str]:
    workflow_name = normalize_whitespace(str(pipeline.get("workflow_name", "default"))) or "default"
    data_root = normalize_whitespace(str(pipeline.get("data_root", "data"))) or "data"
    exports_root = normalize_whitespace(str(pipeline.get("exports_root", "exports"))) or "exports"
    duckdb_path = normalize_whitespace(str(pipeline.get("duckdb_path", "state/pipeline.duckdb"))) or "state/pipeline.duckdb"

    manifest_csv = (
        f"manifests/{workflow_name}/videos.csv"
        if workflow_name not in {"default", "cc_default"}
        else "manifests/videos.csv"
    )
    return {
        "regex_config": "config/regex.yaml",
        "manifest_csv": manifest_csv,
        "title_overrides": "overrides/title_overrides.csv",
        "qa_overrides": "overrides/qa_overrides.yaml",
        "state_db": duckdb_path,
        "logs_dir": str(Path(duckdb_path).parent / "logs"),
        "captions_dir": str(Path(data_root) / "captions"),
        "raw_audio_dir": str(Path(data_root) / "raw"),
        "transcripts_dir": str(Path(data_root) / "transcripts"),
        "diarization_dir": str(Path(data_root) / "diarization"),
        "processed_answers": str(Path(data_root) / "processed" / "answers.parquet"),
        "processed_metrics": str(Path(data_root) / "processed" / "metrics.parquet"),
        "exports_metrics": str(Path(exports_root) / "metrics.json"),
        "exports_index": str(Path(exports_root) / "index.json"),
        "exports_answers_dir": str(Path(exports_root) / "answers"),
        "exports_report_json": str(Path(exports_root) / "report.json"),
        "exports_report_md": str(Path(exports_root) / "report.md"),
        "exports_debug_dir": str(Path(exports_root) / "debug"),
    }


def resolve_paths(config: dict[str, Any], config_path: Path) -> ProjectPaths:
    repo_root = config_path.resolve().parent.parent
    pipeline = config.get("pipeline", {})
    defaults = _default_paths_map(pipeline if isinstance(pipeline, dict) else {})
    raw_paths = config.get("paths", {})
    if raw_paths is None:
        raw_paths = {}
    if not isinstance(raw_paths, dict):
        raise ValueError("project.yaml paths must be a mapping")
    paths = {**defaults, **raw_paths}

    return ProjectPaths(
        repo_root=repo_root,
        regex_config=_resolve_path(repo_root, paths.get("regex_config"), "regex_config"),
        manifest_csv=_resolve_path(repo_root, paths.get("manifest_csv"), "manifest_csv"),
        title_overrides=_resolve_path(repo_root, paths.get("title_overrides"), "title_overrides"),
        qa_overrides=_resolve_path(repo_root, paths.get("qa_overrides"), "qa_overrides"),
        state_db=_resolve_path(repo_root, paths.get("state_db"), "state_db"),
        logs_dir=_resolve_path(repo_root, paths.get("logs_dir"), "logs_dir"),
        captions_dir=_resolve_path(repo_root, paths.get("captions_dir"), "captions_dir"),
        raw_audio_dir=_resolve_path(repo_root, paths.get("raw_audio_dir"), "raw_audio_dir"),
        transcripts_dir=_resolve_path(repo_root, paths.get("transcripts_dir"), "transcripts_dir"),
        processed_answers=_resolve_path(repo_root, paths.get("processed_answers"), "processed_answers"),
        processed_metrics=_resolve_path(repo_root, paths.get("processed_metrics"), "processed_metrics"),
        exports_metrics=_resolve_path(repo_root, paths.get("exports_metrics"), "exports_metrics"),
        exports_index=_resolve_path(repo_root, paths.get("exports_index"), "exports_index"),
        exports_answers_dir=_resolve_path(repo_root, paths.get("exports_answers_dir"), "exports_answers_dir"),
        exports_report_json=_resolve_path(repo_root, paths.get("exports_report_json"), "exports_report_json"),
        exports_report_md=_resolve_path(repo_root, paths.get("exports_report_md"), "exports_report_md"),
        diarization_dir=_resolve_path(repo_root, paths.get("diarization_dir"), "diarization_dir"),
        exports_debug_dir=_resolve_path(repo_root, paths.get("exports_debug_dir"), "exports_debug_dir"),
    )


def ensure_directory_layout(paths: ProjectPaths) -> None:
    directories = [
        paths.regex_config.parent,
        paths.manifest_csv.parent,
        paths.title_overrides.parent,
        paths.qa_overrides.parent,
        paths.state_db.parent,
        paths.logs_dir,
        paths.captions_dir,
        paths.raw_audio_dir,
        paths.transcripts_dir,
        paths.diarization_dir,
        paths.processed_answers.parent,
        paths.processed_metrics.parent,
        paths.exports_metrics.parent,
        paths.exports_index.parent,
        paths.exports_answers_dir,
        paths.exports_debug_dir,
        paths.exports_report_json.parent,
        paths.exports_report_md.parent,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def build_step_logger(step_name: str, logs_dir: Path) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"hockey_pipeline.{step_name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(logs_dir / f"{step_name}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def normalize_whitespace(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.split())


def parse_bool(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "y"}


def parse_interview_date(raw_value: str | None) -> tuple[str, str]:
    value = normalize_whitespace(raw_value)
    if not value:
        return "", "empty date value"

    for date_format in ("%Y-%m-%d", "%m.%d.%y"):
        try:
            parsed = dt.datetime.strptime(value, date_format)
            return parsed.date().isoformat(), ""
        except ValueError:
            continue
    return "", f"unsupported date format: {value}"


def merge_error_messages(*messages: str) -> str:
    cleaned = [message.strip() for message in messages if message and message.strip()]
    return " | ".join(cleaned)


def selected_video_ids(config: dict[str, Any]) -> set[str]:
    pipeline = config.get("pipeline", {})
    raw = pipeline.get("target_video_ids", [])
    if raw is None:
        return set()
    if isinstance(raw, str):
        raw_values = [part.strip() for part in raw.split(",")]
    elif isinstance(raw, list):
        raw_values = [str(item).strip() for item in raw]
    else:
        return set()
    return {value for value in raw_values if value}


def filter_selected_videos(records: list[dict[str, Any]], selected_ids: set[str]) -> list[dict[str, Any]]:
    if not selected_ids:
        return records
    filtered: list[dict[str, Any]] = []
    for record in records:
        video_id = normalize_whitespace(str(record.get("video_id")))
        if video_id in selected_ids:
            filtered.append(record)
    return filtered


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _json_default(value: Any) -> Any:
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    return str(value)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=True, indent=2, sort_keys=True, default=_json_default)
        handle.write("\n")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def run_command(command: list[str], logger: logging.Logger, cwd: Path | None = None) -> str:
    logger.info("Running command: %s", " ".join(command))
    completed = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        error_message = completed.stderr.strip() or completed.stdout.strip() or "unknown command error"
        raise RuntimeError(error_message)
    return completed.stdout


def command_exists(command: str) -> bool:
    for item in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(item) / command
        if candidate.exists() and os.access(candidate, os.X_OK):
            return True
    return False


def yt_dlp_runtime_args(config: dict[str, Any]) -> list[str]:
    pipeline = config.get("pipeline", {})
    args: list[str] = []
    if parse_bool(pipeline.get("yt_dlp_ignore_config", True)):
        args.append("--ignore-config")
    if parse_bool(pipeline.get("yt_dlp_no_check_certificate", False)):
        args.append("--no-check-certificate")
    return args


def run_yt_dlp(args: list[str], logger: logging.Logger, cwd: Path | None = None) -> str:
    if command_exists("yt-dlp"):
        return run_command(["yt-dlp", *args], logger=logger, cwd=cwd)
    return run_command([sys.executable, "-m", "yt_dlp", *args], logger=logger, cwd=cwd)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class StateStore:
    def __init__(self, db_path: Path):
        if duckdb is None:
            raise ModuleNotFoundError(
                "duckdb is required. Install dependencies with: pip install -r requirements.txt"
            )
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(db_path))
        self._ensure_schema()

    def _ensure_columns(self, table_name: str, columns: dict[str, str]) -> None:
        info = self._conn.execute(f"PRAGMA table_info('{table_name}')").fetchall()
        existing = {row[1] for row in info}
        for column_name, column_type in columns.items():
            if column_name in existing:
                continue
            self._conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")

    def _ensure_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS step_runs (
                run_id VARCHAR PRIMARY KEY,
                context_id VARCHAR,
                step_name VARCHAR NOT NULL,
                started_at TIMESTAMP NOT NULL,
                finished_at TIMESTAMP,
                status VARCHAR NOT NULL,
                details_json VARCHAR NOT NULL
            )
            """
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS manifest_inventory (
                video_id VARCHAR,
                url VARCHAR,
                raw_title VARCHAR,
                published_at VARCHAR,
                interview_type VARCHAR,
                interviewee_name VARCHAR,
                interview_date VARCHAR,
                is_eligible BOOLEAN,
                parse_error VARCHAR,
                force_include BOOLEAN,
                force_exclude BOOLEAN,
                updated_at TIMESTAMP
            )
            """
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS captions_state (
                video_id VARCHAR,
                caption_path VARCHAR,
                caption_format VARCHAR,
                caption_hash VARCHAR,
                source_kind VARCHAR,
                char_count BIGINT,
                is_usable BOOLEAN,
                status VARCHAR,
                error VARCHAR,
                updated_at TIMESTAMP
            )
            """
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audio_state (
                video_id VARCHAR,
                audio_path VARCHAR,
                audio_hash VARCHAR,
                status VARCHAR,
                error VARCHAR,
                updated_at TIMESTAMP
            )
            """
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transcribe_state (
                video_id VARCHAR,
                audio_hash VARCHAR,
                model_name VARCHAR,
                transcript_path VARCHAR,
                transcript_hash VARCHAR,
                duration_sec DOUBLE,
                started_at TIMESTAMP,
                finished_at TIMESTAMP,
                status VARCHAR,
                error VARCHAR,
                updated_at TIMESTAMP
            )
            """
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS diarize_state (
                video_id VARCHAR,
                workflow_name VARCHAR,
                run_context_id VARCHAR,
                audio_path VARCHAR,
                audio_hash VARCHAR,
                backend VARCHAR,
                num_speakers INTEGER,
                diarization_path VARCHAR,
                diarization_hash VARCHAR,
                started_at TIMESTAMP,
                finished_at TIMESTAMP,
                duration_sec DOUBLE,
                status VARCHAR,
                error VARCHAR,
                updated_at TIMESTAMP
            )
            """
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS normalize_state (
                video_id VARCHAR,
                source_kind VARCHAR,
                input_hash VARCHAR,
                transcript_path VARCHAR,
                transcript_hash VARCHAR,
                segment_count BIGINT,
                raw_segment_count BIGINT,
                dedup_segment_count BIGINT,
                chunk_count BIGINT,
                status VARCHAR,
                error VARCHAR,
                updated_at TIMESTAMP
            )
            """
        )

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS segment_state (
                video_id VARCHAR,
                chunk_count BIGINT,
                qa_pairs BIGINT,
                answer_rows BIGINT,
                prompt_word_count BIGINT,
                answer_word_count BIGINT,
                quality_score DOUBLE,
                needs_review BOOLEAN,
                monologue BOOLEAN,
                status VARCHAR,
                error VARCHAR,
                updated_at TIMESTAMP
            )
            """
        )

        self._ensure_columns(
            "normalize_state",
            {
                "raw_segment_count": "BIGINT",
                "dedup_segment_count": "BIGINT",
                "chunk_count": "BIGINT",
            },
        )
        self._ensure_columns(
            "segment_state",
            {
                "needs_review": "BOOLEAN",
                "monologue": "BOOLEAN",
            },
        )
        self._ensure_columns("step_runs", {"context_id": "VARCHAR"})
        self._ensure_columns(
            "transcribe_state",
            {
                "duration_sec": "DOUBLE",
                "started_at": "TIMESTAMP",
                "finished_at": "TIMESTAMP",
            },
        )
        self._ensure_columns(
            "diarize_state",
            {
                "workflow_name": "VARCHAR",
                "run_context_id": "VARCHAR",
                "audio_path": "VARCHAR",
                "audio_hash": "VARCHAR",
                "backend": "VARCHAR",
                "num_speakers": "INTEGER",
                "diarization_path": "VARCHAR",
                "diarization_hash": "VARCHAR",
                "started_at": "TIMESTAMP",
                "finished_at": "TIMESTAMP",
                "duration_sec": "DOUBLE",
                "status": "VARCHAR",
                "error": "VARCHAR",
            },
        )

    def start_step(self, step_name: str) -> str:
        context_id = normalize_whitespace(os.environ.get("PIPELINE_CONTEXT_ID"))
        if not context_id:
            context_id = uuid.uuid4().hex
        self._conn.execute(
            """
            UPDATE step_runs
            SET finished_at = ?, status = ?, details_json = ?
            WHERE step_name = ? AND status = ?
            """,
            [
                utc_now(),
                "aborted",
                json.dumps({"message": "superseded by a newer run"}, sort_keys=True),
                step_name,
                "running",
            ],
        )
        run_id = uuid.uuid4().hex
        self._conn.execute(
            """
            INSERT INTO step_runs (run_id, context_id, step_name, started_at, finished_at, status, details_json)
            VALUES (?, ?, ?, ?, NULL, ?, ?)
            """,
            [run_id, context_id, step_name, utc_now(), "running", "{}"],
        )
        return run_id

    def finish_step(self, run_id: str, status: str, details: dict[str, Any]) -> None:
        self._conn.execute(
            """
            UPDATE step_runs
            SET finished_at = ?, status = ?, details_json = ?
            WHERE run_id = ?
            """,
            [utc_now(), status, json.dumps(details, sort_keys=True), run_id],
        )

    def replace_manifest_inventory(self, records: list[dict[str, Any]]) -> None:
        self._conn.execute("DELETE FROM manifest_inventory")
        if not records:
            return

        now = utc_now()
        rows = []
        for record in records:
            rows.append(
                [
                    record.get("video_id", ""),
                    record.get("url", ""),
                    record.get("raw_title", ""),
                    record.get("published_at", ""),
                    record.get("interview_type", ""),
                    record.get("interviewee_name", ""),
                    record.get("interview_date", ""),
                    bool(record.get("is_eligible", False)),
                    record.get("parse_error", ""),
                    bool(record.get("force_include", False)),
                    bool(record.get("force_exclude", False)),
                    now,
                ]
            )

        self._conn.executemany(
            """
            INSERT INTO manifest_inventory (
                video_id,
                url,
                raw_title,
                published_at,
                interview_type,
                interviewee_name,
                interview_date,
                is_eligible,
                parse_error,
                force_include,
                force_exclude,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    def fetch_manifest_inventory(self, eligible_only: bool = False) -> list[dict[str, Any]]:
        query = """
            SELECT
                video_id,
                url,
                raw_title,
                published_at,
                interview_type,
                interviewee_name,
                interview_date,
                is_eligible,
                parse_error,
                force_include,
                force_exclude
            FROM manifest_inventory
        """
        if eligible_only:
            query += " WHERE is_eligible = TRUE"
        query += " ORDER BY interview_date, video_id"

        cursor = self._conn.execute(query)
        rows = cursor.fetchall()
        columns = [item[0] for item in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    def latest_context_id(self) -> str:
        cursor = self._conn.execute(
            """
            SELECT context_id
            FROM step_runs
            WHERE context_id IS NOT NULL AND context_id <> ''
            ORDER BY started_at DESC
            LIMIT 1
            """
        )
        row = cursor.fetchone()
        if row is None:
            return ""
        return normalize_whitespace(str(row[0]))

    def fetch_step_runs(self, context_id: str) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            """
            SELECT
                run_id,
                context_id,
                step_name,
                started_at,
                finished_at,
                status,
                details_json
            FROM step_runs
            WHERE context_id = ?
            ORDER BY started_at
            """,
            [context_id],
        )
        rows = cursor.fetchall()
        columns = [item[0] for item in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    def get_caption_state(self, video_id: str) -> dict[str, Any] | None:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                caption_path,
                caption_format,
                caption_hash,
                source_kind,
                char_count,
                is_usable,
                status,
                error,
                updated_at
            FROM captions_state
            WHERE video_id = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            [video_id],
        )
        row = cursor.fetchone()
        if row is None:
            return None
        columns = [item[0] for item in cursor.description]
        return dict(zip(columns, row))

    def fetch_caption_states(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                caption_path,
                caption_format,
                caption_hash,
                source_kind,
                char_count,
                is_usable,
                status,
                error,
                updated_at
            FROM captions_state
            """
        )
        rows = cursor.fetchall()
        columns = [item[0] for item in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    def upsert_caption_state(self, item: dict[str, Any]) -> None:
        self._conn.execute("DELETE FROM captions_state WHERE video_id = ?", [item["video_id"]])
        self._conn.execute(
            """
            INSERT INTO captions_state (
                video_id,
                caption_path,
                caption_format,
                caption_hash,
                source_kind,
                char_count,
                is_usable,
                status,
                error,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                item.get("video_id", ""),
                item.get("caption_path", ""),
                item.get("caption_format", ""),
                item.get("caption_hash", ""),
                item.get("source_kind", ""),
                int(item.get("char_count", 0)),
                bool(item.get("is_usable", False)),
                item.get("status", ""),
                item.get("error", ""),
                utc_now(),
            ],
        )

    def get_audio_state(self, video_id: str) -> dict[str, Any] | None:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                audio_path,
                audio_hash,
                status,
                error,
                updated_at
            FROM audio_state
            WHERE video_id = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            [video_id],
        )
        row = cursor.fetchone()
        if row is None:
            return None
        columns = [item[0] for item in cursor.description]
        return dict(zip(columns, row))

    def fetch_audio_states(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                audio_path,
                audio_hash,
                status,
                error,
                updated_at
            FROM audio_state
            """
        )
        rows = cursor.fetchall()
        columns = [item[0] for item in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    def upsert_audio_state(self, item: dict[str, Any]) -> None:
        self._conn.execute("DELETE FROM audio_state WHERE video_id = ?", [item["video_id"]])
        self._conn.execute(
            """
            INSERT INTO audio_state (
                video_id,
                audio_path,
                audio_hash,
                status,
                error,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                item.get("video_id", ""),
                item.get("audio_path", ""),
                item.get("audio_hash", ""),
                item.get("status", ""),
                item.get("error", ""),
                utc_now(),
            ],
        )

    def get_transcribe_state(self, video_id: str) -> dict[str, Any] | None:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                audio_hash,
                model_name,
                transcript_path,
                transcript_hash,
                duration_sec,
                started_at,
                finished_at,
                status,
                error,
                updated_at
            FROM transcribe_state
            WHERE video_id = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            [video_id],
        )
        row = cursor.fetchone()
        if row is None:
            return None
        columns = [item[0] for item in cursor.description]
        return dict(zip(columns, row))

    def fetch_transcribe_states(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                audio_hash,
                model_name,
                transcript_path,
                transcript_hash,
                duration_sec,
                started_at,
                finished_at,
                status,
                error,
                updated_at
            FROM transcribe_state
            """
        )
        rows = cursor.fetchall()
        columns = [item[0] for item in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    def upsert_transcribe_state(self, item: dict[str, Any]) -> None:
        self._conn.execute("DELETE FROM transcribe_state WHERE video_id = ?", [item["video_id"]])
        self._conn.execute(
            """
            INSERT INTO transcribe_state (
                video_id,
                audio_hash,
                model_name,
                transcript_path,
                transcript_hash,
                duration_sec,
                started_at,
                finished_at,
                status,
                error,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                item.get("video_id", ""),
                item.get("audio_hash", ""),
                item.get("model_name", ""),
                item.get("transcript_path", ""),
                item.get("transcript_hash", ""),
                float(item.get("duration_sec", 0.0)),
                item.get("started_at"),
                item.get("finished_at"),
                item.get("status", ""),
                item.get("error", ""),
                utc_now(),
            ],
        )

    def get_normalize_state(self, video_id: str) -> dict[str, Any] | None:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                source_kind,
                input_hash,
                transcript_path,
                transcript_hash,
                segment_count,
                raw_segment_count,
                dedup_segment_count,
                chunk_count,
                status,
                error,
                updated_at
            FROM normalize_state
            WHERE video_id = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            [video_id],
        )
        row = cursor.fetchone()
        if row is None:
            return None
        columns = [item[0] for item in cursor.description]
        return dict(zip(columns, row))

    def get_diarize_state(self, video_id: str) -> dict[str, Any] | None:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                workflow_name,
                run_context_id,
                audio_path,
                audio_hash,
                backend,
                num_speakers,
                diarization_path,
                diarization_hash,
                started_at,
                finished_at,
                duration_sec,
                status,
                error,
                updated_at
            FROM diarize_state
            WHERE video_id = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            [video_id],
        )
        row = cursor.fetchone()
        if row is None:
            return None
        columns = [item[0] for item in cursor.description]
        return dict(zip(columns, row))

    def fetch_normalize_states(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                source_kind,
                input_hash,
                transcript_path,
                transcript_hash,
                segment_count,
                raw_segment_count,
                dedup_segment_count,
                chunk_count,
                status,
                error,
                updated_at
            FROM normalize_state
            """
        )
        rows = cursor.fetchall()
        columns = [item[0] for item in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    def fetch_diarize_states(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                workflow_name,
                run_context_id,
                audio_path,
                audio_hash,
                backend,
                num_speakers,
                diarization_path,
                diarization_hash,
                started_at,
                finished_at,
                duration_sec,
                status,
                error,
                updated_at
            FROM diarize_state
            """
        )
        rows = cursor.fetchall()
        columns = [item[0] for item in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    def fetch_segment_states(self) -> list[dict[str, Any]]:
        cursor = self._conn.execute(
            """
            SELECT
                video_id,
                chunk_count,
                qa_pairs,
                answer_rows,
                prompt_word_count,
                answer_word_count,
                quality_score,
                needs_review,
                monologue,
                status,
                error,
                updated_at
            FROM segment_state
            """
        )
        rows = cursor.fetchall()
        columns = [item[0] for item in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    def upsert_normalize_state(self, item: dict[str, Any]) -> None:
        self._conn.execute("DELETE FROM normalize_state WHERE video_id = ?", [item["video_id"]])
        self._conn.execute(
            """
            INSERT INTO normalize_state (
                video_id,
                source_kind,
                input_hash,
                transcript_path,
                transcript_hash,
                segment_count,
                raw_segment_count,
                dedup_segment_count,
                chunk_count,
                status,
                error,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                item.get("video_id", ""),
                item.get("source_kind", ""),
                item.get("input_hash", ""),
                item.get("transcript_path", ""),
                item.get("transcript_hash", ""),
                int(item.get("segment_count", 0)),
                int(item.get("raw_segment_count", 0)),
                int(item.get("dedup_segment_count", 0)),
                int(item.get("chunk_count", 0)),
                item.get("status", ""),
                item.get("error", ""),
                utc_now(),
            ],
        )

    def upsert_diarize_state(self, item: dict[str, Any]) -> None:
        self._conn.execute("DELETE FROM diarize_state WHERE video_id = ?", [item["video_id"]])
        self._conn.execute(
            """
            INSERT INTO diarize_state (
                video_id,
                workflow_name,
                run_context_id,
                audio_path,
                audio_hash,
                backend,
                num_speakers,
                diarization_path,
                diarization_hash,
                started_at,
                finished_at,
                duration_sec,
                status,
                error,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                item.get("video_id", ""),
                item.get("workflow_name", ""),
                item.get("run_context_id", ""),
                item.get("audio_path", ""),
                item.get("audio_hash", ""),
                item.get("backend", ""),
                int(item.get("num_speakers", 0)),
                item.get("diarization_path", ""),
                item.get("diarization_hash", ""),
                item.get("started_at"),
                item.get("finished_at"),
                float(item.get("duration_sec", 0.0)),
                item.get("status", ""),
                item.get("error", ""),
                utc_now(),
            ],
        )

    def upsert_segment_state(self, item: dict[str, Any]) -> None:
        self._conn.execute("DELETE FROM segment_state WHERE video_id = ?", [item["video_id"]])
        self._conn.execute(
            """
            INSERT INTO segment_state (
                video_id,
                chunk_count,
                qa_pairs,
                answer_rows,
                prompt_word_count,
                answer_word_count,
                quality_score,
                needs_review,
                monologue,
                status,
                error,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                item.get("video_id", ""),
                int(item.get("chunk_count", 0)),
                int(item.get("qa_pairs", 0)),
                int(item.get("answer_rows", 0)),
                int(item.get("prompt_word_count", 0)),
                int(item.get("answer_word_count", 0)),
                float(item.get("quality_score", 0.0)),
                bool(item.get("needs_review", False)),
                bool(item.get("monologue", False)),
                item.get("status", ""),
                item.get("error", ""),
                utc_now(),
            ],
        )

    def close(self) -> None:
        self._conn.close()


def run_placeholder_step(step_name: str, config_path: Path) -> int:
    config = load_project_config(config_path)
    paths = resolve_paths(config, config_path)
    ensure_directory_layout(paths)
    logger = build_step_logger(step_name, paths.logs_dir)

    state = StateStore(paths.state_db)
    run_id = state.start_step(step_name)
    message = "Step scaffolded. Implementation pending."
    logger.info(message)
    state.finish_step(run_id, "pending", {"message": message})
    state.close()

    print(f"{step_name}: {message}")
    return 0
