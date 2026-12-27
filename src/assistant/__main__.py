"""Entry point for `python -m assistant`."""

import sys

from assistant import cli

if __name__ == "__main__":
    sys.exit(cli.main())
