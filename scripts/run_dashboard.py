"""Print the Streamlit dashboard command for H-MARS."""

from __future__ import annotations


def main() -> None:
    """Print dashboard command."""

    print("Start Streamlit with:")
    print('$env:PYTHONPATH="src"')
    print("streamlit run src/hmars/dashboard/app.py")


if __name__ == "__main__":
    main()
