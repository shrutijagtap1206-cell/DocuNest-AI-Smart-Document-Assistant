import logging
from pathlib import Path


def configure_logging(log_dir: str | Path, enable_file: bool = True) -> logging.Logger:
    """Configure application logger (file-backed locally, stream-only in deploy mode)."""
    logger = logging.getLogger("docunest")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        if enable_file:
            directory = Path(log_dir)
            directory.mkdir(parents=True, exist_ok=True)
            handler: logging.Handler = logging.FileHandler(
                directory / "docunest.log", encoding="utf-8"
            )
        else:
            handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        logger.addHandler(handler)
    return logger
