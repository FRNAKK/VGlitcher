"""PyInstaller entry point for the vglitcher executable."""

import sys

from vglitcher.cli import main

if __name__ == "__main__":
    sys.exit(main())
