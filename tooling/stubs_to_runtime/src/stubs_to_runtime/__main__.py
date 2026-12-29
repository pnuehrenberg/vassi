"""Entry point for: python -m stubs_to_runtime <package> [--check]"""

import sys

from .generate import cli

sys.exit(cli())
