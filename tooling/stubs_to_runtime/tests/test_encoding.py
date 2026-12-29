"""Files are read and written as UTF-8, whatever the locale is."""

import os
import subprocess
import sys
from pathlib import Path

STUB = '''\
class Angle:
    """An angle in °."""
    def turn(self, unit: str = "°") -> int:
        """Turn by 5 °."""
        ...
'''


def test_an_ascii_locale_does_not_change_the_files(tmp_path: Path) -> None:
    _ = (tmp_path / "__init__.pyi").write_text(STUB, encoding="utf-8")
    ascii_locale = {"LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    for options in ([], ["--check"]):
        result = subprocess.run(
            [sys.executable, "-m", "stubs_to_runtime", str(tmp_path), *options],
            env=os.environ | ascii_locale,
            capture_output=True,
            encoding="utf-8",
        )
        assert result.returncode == 0, (options, result.stdout, result.stderr)

    for name in ("_signatures.py", "_docstrings.py"):
        assert "°" in (tmp_path / name).read_text(encoding="utf-8")
