"""Print the FastAPI server command for H-MARS."""

from __future__ import annotations


def main() -> None:
    """Print API server command."""

    print("Start FastAPI with:")
    print('$env:PYTHONPATH="src"')
    print("uvicorn hmars.api.app:app --reload")


if __name__ == "__main__":
    main()
