"""Project file: which files belong together, and the settings of the display."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable
from itertools import chain, count
from pathlib import Path
from typing import Annotated, ClassVar

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue

from vassi._files import write_file

from ._files import read_text

VIDEO_SUFFIXES = (".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg")


def as_list(value: object) -> object:
    """A single path as a list with one path."""
    return [value] if isinstance(value, str | Path) else value


Paths = Annotated[list[Path], BeforeValidator(as_list), Field(min_length=1)]


class Project(BaseModel):
    """Files and settings of one project.

    ``videos`` maps the name of a group to its video, or to the consecutive parts of its
    video.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    tracks: Path | None = None
    observations: dict[str, Path] = {}
    videos: dict[str, Paths] = {}
    settings: dict[str, JsonValue] = {}

    @staticmethod
    def from_file(path: Path) -> Project:
        """Read a project file. Relative paths start at the folder of this file."""
        project = Project.model_validate_json(read_text(path))
        folder = path.resolve().parent
        return Project(
            tracks=project.tracks and folder / project.tracks,
            observations={
                name: folder / file for name, file in project.observations.items()
            },
            videos={
                group: [folder / file for file in files]
                for group, files in project.videos.items()
            },
            settings=project.settings,
        )

    def to_file(self, path: Path) -> None:
        """Write a project file."""
        if path.suffix.lower() != ".json":
            raise ValueError("the name of a project file must end with .json")
        write_file(path, self.model_dump_json(indent=2) + "\n")


class ProjectChanges(BaseModel):
    """Changes of a project. The files that it does not name stay as they are.

    ``added`` are files with observations, and ``removed`` the names of tables. An empty
    list removes the video of a group.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    tracks: Path | None = None
    added: list[Path] = []
    removed: list[str] = []
    videos: dict[str, list[Path]] = {}
    settings: dict[str, JsonValue] | None = None

    def apply(self, project: Project, tables: Collection[str]) -> Project:
        """The project with these changes. ``tables`` are the names of the open tables.

        A new table has the name of its file, with a number if this name is in use.
        """
        observations = {
            name: file
            for name, file in project.observations.items()
            if name not in self.removed
        }
        for file in self.added:
            observations[free_name(file.stem, {*tables, *observations})] = file
        videos = {**project.videos, **self.videos}
        return Project(
            tracks=self.tracks or project.tracks,
            observations=observations,
            videos={group: files for group, files in videos.items() if files},
            settings=project.settings if self.settings is None else self.settings,
        )


def free_name(name: str, used: Collection[str]) -> str:
    """The name, or the name with the first number that makes it a new one."""
    names = chain([name], (f"{name} ({number})" for number in count(2)))
    return next(candidate for candidate in names if candidate not in used)


def list_videos(folder: Path) -> list[Path]:
    """Video files in a folder, sorted by name, without hidden ones."""
    return sorted(
        file
        for file in folder.iterdir()
        if file.suffix.lower() in VIDEO_SUFFIXES and not file.name.startswith(".")
    )


def find_parts(name: str, files: list[Path]) -> list[Path]:
    """The video that contains a name, or its numbered parts.

    Empty if the choice is not clear.
    """
    whole_name = re.compile(rf"(?<![^\W_]){re.escape(name)}(?![^\W_])")
    partial = [file for file in files if whole_name.search(file.stem)]
    if len(partial) == 1:
        return partial
    numbered = [
        re.fullmatch(rf"(.*{re.escape(name)}\D*)(\d+)", file.stem) for file in partial
    ]
    parts = {
        int(match[2]): file
        for match, file in zip(numbered, partial, strict=True)
        if match
    }
    beginnings = {match[1] for match in numbered if match}
    if len(parts) == len(partial) and len(beginnings) == 1:
        return [parts[number] for number in sorted(parts)]
    return []


def match_videos(groups: Iterable[str], files: list[Path]) -> dict[str, list[Path]]:
    """Find the videos of each group by name.

    The name of a file has to be the last part of the name of the group, or contain it
    as a whole word. Several files are taken as parts of one video if only a number at
    their end differs. Groups with the same last part are left out, and groups that
    would share a file.
    """
    names = {group: group.rsplit("/", 1)[-1] for group in groups}
    counts = Counter(names.values())
    unique = {group: name for group, name in names.items() if counts[name] == 1}
    by_name = {file.stem: file for file in reversed(files)}
    exact = {
        group: [by_name[name]] for group, name in unique.items() if name in by_name
    }
    others = [file for file in files if [file] not in exact.values()]
    partial = {
        group: find_parts(name, others)
        for group, name in unique.items()
        if group not in exact
    }
    uses = Counter(file for parts in partial.values() for file in parts)
    clear = {
        group: parts
        for group, parts in partial.items()
        if parts and all(uses[file] == 1 for file in parts)
    }
    return exact | clear
