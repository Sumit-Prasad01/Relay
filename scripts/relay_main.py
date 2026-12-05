"""Standalone CLI entrypoint for PyInstaller packaging of Relay."""

from __future__ import annotations

import multiprocessing
import sys

from Relay.cli.app import app


def main() -> None:
    """Run the Relay Typer CLI application."""
    multiprocessing.freeze_support()
    app()


if __name__ == "__main__":
    sys.exit(main())
