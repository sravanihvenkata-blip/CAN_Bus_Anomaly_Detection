"""Presenting the conclusion"""
from pathlib import Path
from presenter import presenter  # type: ignore


def _intro() -> None:

    base = Path(__file__).resolve().parents[0]
    slides_dir = base / "slides"

    slide_files = sorted(list(slides_dir.glob("conclusion*.png")))

    presenter(slides=slide_files, ran_seed=42, length=21)


def conclusion() -> None:
    """
    Docstring für conclusion
    """
    _intro()


if __name__ == '__main__':
    conclusion()
