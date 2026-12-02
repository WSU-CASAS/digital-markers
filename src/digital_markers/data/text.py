from dataclasses import dataclass
from pathlib import Path


@dataclass
class TextRecording:
    """A transcript stored as text or in a UTF-8 text file."""

    filename: str
    text: str | None = None
    path: Path | None = None

    def __post_init__(self) -> None:
        if not self.filename or Path(self.filename).name != self.filename:
            raise ValueError("filename must be a non-empty file name without directory components")
        if (self.text is None) == (self.path is None):
            raise ValueError("provide exactly one of text or path")
        if self.text is not None and not isinstance(self.text, str):
            raise ValueError("text must be a string")
        if self.path is not None:
            self.path = Path(self.path).expanduser()


def read_transcript_directory(directory: str | Path) -> list[TextRecording]:
    """Return path-backed transcripts from a directory and its subdirectories."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Transcript directory not found: {root}")
    return [
        TextRecording(filename=path.name, path=path)
        for path in sorted(root.rglob("*"), key=lambda item: str(item).lower())
        if path.is_file() and path.suffix.lower() == ".txt"
    ]
