"""The widget for JupyterLab."""

# The documentation links the types of `Review` only without postponed annotations.

from base64 import b64encode
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from hashlib import sha256
from pathlib import Path
from string import Template
from typing import Literal
from weakref import finalize

from vassi.containers.dataset import Dataset
from vassi.tabular_intervals import IntervalTable, QuantizedIntervalTable

from ._server import Server, page_script
from ._session import Session, build_session

# JupyterLab stores the URL of its server in the page. The kernel is reached through
# this server, also if the browser runs on another machine. The same output can be on
# the page several times. The page of a saved notebook runs this script again. After the
# kernel has ended, its port can belong to another user, whose script does not have the
# right checksum.
EMBED = Template("""
<vassi-review data-path="$path"></vassi-review>
<script type="module">
const selector = 'vassi-review[data-path="$path"]:not([base])';
const widgets = document.querySelectorAll(selector);
try {
  const page = document.getElementById("jupyter-config-data");
  if (!page) throw new Error("this page is not JupyterLab");
  const { baseUrl } = JSON.parse(page.textContent);
  const base = new URL(baseUrl + "proxy/$port$path", location.origin).href;
  const script = document.createElement("script");
  Object.assign(script, { type: "module", integrity: "$integrity" });
  await new Promise((resolve, reject) => {
    Object.assign(script, { src: base + "static/review.js", onload: resolve });
    script.onerror = () => reject(new Error("the script was not loaded"));
    document.head.append(script);
  });
  for (const widget of widgets) widget.setAttribute("base", base);
} catch (error) {
  for (const widget of widgets) {
    widget.textContent = "The review interface cannot be loaded. Run the cell again, "
      + "or restart the kernel. If this does not help, install jupyter-server-proxy in "
      + "the environment of JupyterLab. (" + error + ")";
  }
}
</script>
""")


@cache
def kernel_server() -> Server:
    """The server of this kernel, which all widgets share."""
    server = Server()
    server.start()
    return server


@cache
def script_integrity() -> str:
    """Checksum of the script of the page, in the form of the HTML attribute."""
    digest = sha256(page_script().read_bytes()).digest()
    return f"sha256-{b64encode(digest).decode()}"


# `display` does not keep a widget, but its output on the page needs the server.
shown_widgets: set["Review"] = set()


class Review:
    """Table of observations with playback of the videos.

    The last line of a notebook cell shows it below the cell. The guide
    :doc:`/guides/reviewing_observations` contains an example.
    """

    def __init__(
        self,
        project: Path | str | None = None,
        *,
        tracks: Dataset | Path | str | None = None,
        observations: IntervalTable
        | QuantizedIntervalTable
        | Path
        | str
        | Mapping[str, IntervalTable | QuantizedIntervalTable | Path | str]
        | None = None,
        videos: Path
        | str
        | Mapping[int | str, Path | str | Sequence[Path | str]]
        | None = None,
        table: str | None = None,
        filters: Mapping[str, Iterable[int | str] | tuple[float | None, float | None]]
        | None = None,
        sort: Mapping[str, Literal["asc", "desc"]] | None = None,
    ) -> None:
        """Open the given files and tables.

        Without arguments, the files are chosen in the interface.

        If all values of ``start`` and ``stop`` in a table of ``observations`` are whole
        numbers, they are timestamps, as for
        :meth:`~vassi.containers.dataset.Dataset.with_annotations`. If one of them has a
        fraction, all are times in the unit of the tracks, and are converted to
        timestamps. Convert a table in which all times are whole seconds first, with
        :meth:`~vassi.tabular_intervals.IntervalTable.quantize` and the :term:`timestep
        <Timestep>`, for example ``table.quantize(0.04)[0]``.

        Args:
            project: Project file that was saved in the interface.
            tracks: :class:`~vassi.containers.dataset.Dataset`, or an Arrow file with
                tracks that vassi wrote.
            observations: :class:`~vassi.tabular_intervals.IntervalTable`,
                :class:`~vassi.tabular_intervals.QuantizedIntervalTable`, or a CSV or
                Arrow file. A mapping gives a name to each of several tables. The
                annotations and predictions of a dataset are added by themselves.
            videos: Folder in which the videos have the names of the groups, or a
                mapping from the group to its video or to a list with the consecutive
                parts of its video.
            table: Name of the table that opens. The default is the first one.
            filters: Filters of this table at the start, by column. A column of labels
                or ids has a list of values, such as ``{"category": ["attack"]}``. A
                column of numbers has a tuple with the lower and the upper limit, which
                are both included, such as ``{"mean_probability": (None, 0.6)}``.
                ``None`` leaves a side open. The limits of a time are in the time unit
                of the interface.
            sort: Columns that sort this table at the start, each with ``"asc"`` or
                ``"desc"``, such as ``{"group": "asc", "start": "desc"}``. Each one
                sorts the rows that are equal in those before it.

        Raises:
            TypeError: If the values in ``filters`` are a single string, or if a column
                of numbers does not have a tuple with two limits.
            ValueError: If the table does not have a column or a value of ``filters`` or
                ``sort``, or if ``start`` or ``stop`` has fractions and ``tracks`` is
                missing.
            FileNotFoundError: If a file is missing, or if vassi was installed without
                the interface.
        """
        _ = page_script()
        self._session: Session = build_session(project, tracks, observations, videos)
        if table is not None or filters or sort:
            self._session.start_with(table, filters or {}, sort or {})
        self._path: str = kernel_server().add(self._session)
        _ = finalize(self, kernel_server().remove, self._path)

    @property
    def tables(self) -> dict[str, QuantizedIntervalTable]:
        """The tables of observations with all edits, and without the deleted rows."""
        return {name: table.remaining() for name, table in self._session.tables.items()}

    def _repr_html_(self) -> str:
        shown_widgets.add(self)
        return EMBED.substitute(
            port=kernel_server().port, path=self._path, integrity=script_integrity()
        )
