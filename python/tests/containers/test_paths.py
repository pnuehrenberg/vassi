"""Every function that takes a path accepts a ``Path`` and a ``str``."""

import re
from pathlib import Path

import pytest

from tests.containers.conftest import make_track_view
from vassi.containers.dataset import Dataset
from vassi.containers.group import Group


@pytest.mark.parametrize("path_type", [Path, str])
@pytest.mark.parametrize("container", [Dataset, Group])
def test_path_types(
    container: type[Dataset] | type[Group],
    path_type: type[Path] | type[str],
    tmp_path: Path,
):
    path = tmp_path / "tracks.arrow"
    make_track_view([(1, 1, [0.0, 1.0]), (1, 2, [0.0, 1.0])]).to_store().to_file(path)
    loaded = container.from_file(path_type(path), element_type="individual")
    assert loaded.num_samples == 4

    missing = path_type(tmp_path / "missing" / "tracks.arrow")
    with pytest.raises(OSError, match=re.escape(f"'{missing}'")):
        _ = container.from_file(missing, element_type="individual")
