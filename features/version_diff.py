import difflib


def diff_versions(old_text: str, new_text: str) -> list[str]:
    """Return unified diff lines between document versions."""
    return list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile="old",
            tofile="new",
            lineterm="",
        )
    )
