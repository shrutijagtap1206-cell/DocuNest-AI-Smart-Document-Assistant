from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
import time

from config.settings import DB_PATH, STORAGE_DIR, UPLOAD_DIR, VECTOR_DIR


@dataclass(frozen=True)
class SessionPaths:
    root: Path
    uploads_dir: Path
    vector_dir: Path
    db_path: Path
    log_dir: Path


def get_deploy_root() -> Path:
    """Return the system temporary root directory for deploy session data."""
    return Path(tempfile.gettempdir()) / "docunest"


def get_session_paths(
    session_id: str | None = None,
    is_deploy: bool = False,
    deploy_root: Path | None = None,
) -> SessionPaths:
    """Return storage paths for local mode (persistent) or deploy mode (per-session temp)."""
    if not is_deploy:
        paths = SessionPaths(
            root=STORAGE_DIR,
            uploads_dir=UPLOAD_DIR,
            vector_dir=VECTOR_DIR,
            db_path=DB_PATH,
            log_dir=STORAGE_DIR,
        )
    else:
        if not session_id:
            raise ValueError("session_id is required in deploy mode.")
        safe_id = Path(session_id).name
        root = (deploy_root or get_deploy_root()) / safe_id
        paths = SessionPaths(
            root=root,
            uploads_dir=root / "uploads",
            vector_dir=root / "vector_store",
            db_path=root / "docunest.db",
            log_dir=root,
        )
    for directory in (paths.root, paths.uploads_dir, paths.vector_dir, paths.log_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return paths


def cleanup_expired_sessions(
    deploy_root: Path | None = None,
    max_age_seconds: int = 7200,
    now: float | None = None,
) -> list[Path]:
    """Delete temporary session folders older than max_age_seconds."""
    root = deploy_root or get_deploy_root()
    if not root.exists():
        return []
    current_time = time.time() if now is None else now
    removed: list[Path] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        age = current_time - entry.stat().st_mtime
        if age > max_age_seconds:
            shutil.rmtree(entry, ignore_errors=True)
            removed.append(entry)
    return removed


def clear_session_data(paths: SessionPaths) -> None:
    """Delete all persisted files for a session and recreate empty directories."""
    shutil.rmtree(paths.root, ignore_errors=True)
    for directory in (paths.root, paths.uploads_dir, paths.vector_dir, paths.log_dir):
        directory.mkdir(parents=True, exist_ok=True)
