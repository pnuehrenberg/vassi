"""Tests for vassi._document.introspect."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from vassi._document import introspect


def _by_path(entries: list[introspect.Entry]) -> dict[str, introspect.Entry]:
    """A collector's entries, keyed by dotted path."""
    return {entry.dotted_path: entry for entry in entries}


def _collect(source: str) -> dict[str, introspect.Entry]:
    """Every constant a source snippet yields, keyed by dotted path."""
    return _by_path(
        introspect._collect_constants(  # pyright: ignore[reportPrivateUsage]
            ast.parse(source).body, prefix="m"
        )
    )


# The built-in scorers, which are the documented values of the hyperparameter
# search's ``scoring_function`` argument. Pinned exactly: they reach the
# map only as module-level constants.
SCORER_NAMES = {
    "macro_f1_all_levels",
    "macro_f1_foreground_all_levels",
    "macro_f1_timestamp",
    "macro_f1_foreground_timestamp",
    "macro_f1_predictions",
    "macro_f1_foreground_predictions",
    "macro_f1_annotations",
    "macro_f1_foreground_annotations",
}


def _leaf_names(entry: introspect.Entry) -> set[str]:
    return {member.dotted_path.rsplit(".", 1)[-1] for member in entry.members}


def test_locate_module_pyi_for_package():
    path = introspect.locate_pyi("vassi.postural_features.common")
    assert path is not None
    assert path.name == "__init__.pyi"
    assert path.is_file()


def test_overloaded_method_yields_all_overloads():
    # Group.with_predictions has two @overload signatures in the stub.
    entry = introspect.entry_for("vassi.containers.group.Group.with_predictions")
    assert entry.kind == "method"
    assert len(entry.signatures) == 2
    assert any("AnnotatedPredictedGroup" in s for s in entry.signatures)
    assert any("-> PredictedGroup" in s for s in entry.signatures)


def test_non_overloaded_function_yields_one_signature():
    entry = introspect.entry_for("vassi.postural_features.common.BaseSegment.origin")
    assert len(entry.signatures) == 1
    assert entry.docstring is not None


def test_a_class_page_carries_the_members_it_inherits():
    # the base class is declared in another stub than the subclass
    entry = introspect.entry_for("vassi.trajectory.Schema")
    paths = {member.dotted_path for member in entry.members}
    # an inherited member keeps the path of the class that declares it, which is
    # both where it lives and the path that pulls its page
    assert "vassi.columnar_store.Schema.keys" in paths
    assert "vassi.columnar_store.Schema.buffer" in paths
    assert "vassi.trajectory.Schema.with_timestep" in paths  # its own, unchanged


def test_an_override_shadows_the_member_it_overrides():
    entry = introspect.entry_for("vassi.trajectory.Schema")
    paths = {member.dotted_path for member in entry.members}
    # both classes declare select_keys; the subclass's is the one that applies
    assert "vassi.trajectory.Schema.select_keys" in paths
    assert "vassi.columnar_store.Schema.select_keys" not in paths
    assert len(_leaf_names(entry)) == len(entry.members)  # one page per name


def test_an_inherited_member_resolves_through_the_subclass():
    # A caller reads `schema.keys()` off a trajectory schema, so that is the
    # path they will reach for; it has to resolve.
    entry = introspect.entry_for("vassi.trajectory.Schema.keys")
    assert entry.kind == "method"
    assert entry.dotted_path == "vassi.columnar_store.Schema.keys"
    assert entry.docstring is not None


def test_typing_machinery_is_not_followed_as_a_base_class():
    # Protocol, Generic and ABC resolve outside the package and must not add
    # members or raise on the way past.
    entry = introspect.entry_for("vassi.containers.dataset.Dataset")
    assert all(member.dotted_path.startswith("vassi.") for member in entry.members)


def test_a_stub_is_re_read_after_it_changes(tmp_path: Path):
    # Parses are cached, since following a hierarchy reads the same file once
    # per subclass in it. The bundle is read live, so a rebuild of the stubs
    # under a long-lived session has to be picked up.
    stub = tmp_path / "module.pyi"
    _ = stub.write_text("class A:\n    def before(self) -> None: ...\n")
    first = introspect._parse(stub)  # pyright: ignore[reportPrivateUsage]
    assert introspect._parse(stub) is first  # pyright: ignore[reportPrivateUsage]
    _ = stub.write_text("class A:\n    def after(self) -> None: ...\n")
    os.utime(stub, ns=(0, stub.stat().st_mtime_ns + 1_000_000))
    reparsed = introspect._parse(stub)  # pyright: ignore[reportPrivateUsage]
    assert reparsed is not first
    assert "after" in ast.dump(reparsed)


def test_module_entry_lists_public_classes_and_functions():
    entry = introspect.entry_for("vassi.postural_features.common")
    assert entry.kind == "module"
    names = {m.dotted_path.rsplit(".", 1)[-1] for m in entry.members}
    assert "BaseSegment" in names
    assert "StaticSegment" in names
    # private names are excluded
    assert not any(n.startswith("_") for n in names)


def test_module_entry_lists_the_built_in_scorers():
    entry = introspect.entry_for("vassi.optimization.scoring")
    constants = {
        member.dotted_path.rsplit(".", 1)[-1]
        for member in entry.members
        if member.kind == "constant"
    }
    assert constants == SCORER_NAMES
    # the module's classes and functions are still listed alongside them
    assert {"ScoringFn", "make_scorer"} <= _leaf_names(entry)


def test_constant_resolves_as_a_document_target():
    # The map advertises every listed path as a document() target, so a
    # constant has to resolve on its own and not only as a module member.
    entry = introspect.entry_for("vassi.optimization.scoring.macro_f1_timestamp")
    assert entry.kind == "constant"
    assert len(entry.signatures) == 1
    assert entry.signatures[0].startswith("macro_f1_timestamp = make_scorer(")
    assert "on='timestamp'" in entry.signatures[0]


_CONSTANTS_SOURCE = '''
DOCUMENTED = 2
"""A documented constant. Second sentence."""

UNDOCUMENTED = 1

HIDDEN: _Defaults = _Defaults(size=1)
"""Prose survives even when the declaration cannot be shown."""
'''


def test_collect_constants_reads_attribute_docstrings_and_hides_private_values():
    entries = _collect(_CONSTANTS_SOURCE)
    assert set(entries) == {"m.DOCUMENTED", "m.UNDOCUMENTED", "m.HIDDEN"}
    # prose authored under a constant is picked up
    documented = entries["m.DOCUMENTED"]
    assert documented.docstring == "A documented constant. Second sentence."
    assert documented.signatures == ["DOCUMENTED = 2"]
    # a constant without prose is listed too
    assert entries["m.UNDOCUMENTED"].docstring is None
    assert entries["m.UNDOCUMENTED"].signatures == ["UNDOCUMENTED = 1"]
    # a private annotation and a private value are both dropped, and the prose
    # that has to carry the meaning instead survives intact
    assert entries["m.HIDDEN"].signatures == []
    assert entries["m.HIDDEN"].docstring == (
        "Prose survives even when the declaration cannot be shown."
    )


_INDENTED_DOCSTRING_SOURCE = '''
CONST = 1
"""First line.

    Indented continuation.
"""
'''


def test_attribute_docstring_is_dedented():
    (entry,) = _collect(_INDENTED_DOCSTRING_SOURCE).values()
    assert entry.docstring == "First line.\n\nIndented continuation."


_EXCLUSIONS_SOURCE = """
KEPT = "kept"
T = TypeVar("T")
P = ParamSpec("P")
Ts = TypeVarTuple("Ts")
U = typing.TypeVar("U")
"""


def test_collect_constants_excludes_type_parameters():
    assert set(_collect(_EXCLUSIONS_SOURCE)) == {"m.KEPT"}


def test_only_one_target_of_a_multiple_assignment_would_be_documented():
    # ``A = B = 1`` binds two names; rendering it under the first alone would
    # invent a symbol, so the whole statement is skipped.
    assert set(_collect("A = B = 1\nSINGLE = 2\n")) == {"m.SINGLE"}


def test_re_export_aliases_are_not_listed_as_constants():
    source = "Schema = _trajectory.Schema\nAlias = SomeClass\nREAL = 'value'\n"
    assert set(_collect(source)) == {"m.REAL"}


def test_the_live_re_export_shape_is_excluded():
    # These aliases are masked in the bundle only because locate_pyi prefers
    # the package's stub, so the exclusion is what keeps them out of a package
    # that has no stub.
    source = (introspect.package_root() / "trajectory" / "__init__.py").read_text(
        encoding="utf-8"
    )
    assert "Schema = _trajectory.Schema" in source  # the shape is still there
    assert set(_collect(source)) == set()


_TYPE_ALIAS_SOURCE = """
type Public = Literal["a", "b"]
type Hidden = _Private[int]
"""


def test_type_aliases_render_with_the_type_keyword():
    entries = _collect(_TYPE_ALIAS_SOURCE)
    assert entries["m.Public"].signatures == ["type Public = Literal['a', 'b']"]
    # a private value leaves the keyword and the name, not an empty declaration
    assert entries["m.Hidden"].signatures == ["type Hidden"]


def test_live_type_aliases_render_through_the_type_branch():
    entry = introspect.entry_for("vassi.optimization.metrics.Stage")
    assert entry.kind == "constant"
    assert entry.signatures == [
        "type Stage = Literal['raw', 'smoothed', 'thresholded']"
    ]


def test_a_private_constant_is_not_a_document_target():
    # On the module path __all__ or the leading underscore both hide a private
    # constant; on this path the underscore is the only guard.
    tree = ast.parse("PUBLIC = 1\n_PRIVATE = 2\n")
    resolved = introspect._resolve_in_tree(tree, "m", ["PUBLIC"], {}, frozenset())  # pyright: ignore[reportPrivateUsage]
    assert resolved.dotted_path == "m.PUBLIC"
    with pytest.raises(ValueError):
        _ = introspect._resolve_in_tree(tree, "m", ["_PRIVATE"], {}, frozenset())  # pyright: ignore[reportPrivateUsage]


def test_a_long_value_is_elided_rather_than_dropped():
    cap = introspect._MAX_VALUE_CHARS  # pyright: ignore[reportPrivateUsage]
    short = "[" + ", ".join(f"'item{n}'" for n in range(5)) + "]"
    long = "[" + ", ".join(f"'item{n}'" for n in range(60)) + "]"
    assert len(short) <= cap < len(long)  # the fixture straddles the cap
    entries = _collect(f"SHORT = {short}\nLONG = {long}\n")
    assert entries["m.SHORT"].signatures == [f"SHORT = {short}"]
    # the value is withheld visibly, so the reader knows one exists
    assert entries["m.LONG"].signatures == ["LONG = ..."]


_LEAK_SOURCE = """
KEYWORD = make(_private=1)
LAMBDA = lambda _hidden: 1
STRING = "_PrivateSentinel"
FORWARD: "_Private" = 5
"""


def test_a_private_name_cannot_reach_a_declaration():
    entries = _collect(_LEAK_SOURCE)
    assert set(entries) == {"m.KEYWORD", "m.LAMBDA", "m.STRING", "m.FORWARD"}
    assert entries["m.KEYWORD"].signatures == []
    assert entries["m.LAMBDA"].signatures == []
    assert entries["m.STRING"].signatures == []
    # the quoted annotation is dropped; the public value is still shown
    assert entries["m.FORWARD"].signatures == ["FORWARD = 5"]
    rendered = " ".join(
        signature for entry in entries.values() for signature in entry.signatures
    )
    for private in ("_private", "_hidden", "_PrivateSentinel", "_Private"):
        assert private not in rendered


def test_excluded_bindings_stay_out_of_the_live_tree():
    expressions = _leaf_names(
        introspect.entry_for("vassi.postural_features.expressions")
    )
    assert "Expression" in expressions  # the module was read
    assert "T" not in expressions  # its TypeVar was not
    columnar_store = _leaf_names(introspect.entry_for("vassi.columnar_store"))
    assert "Schema" in columnar_store  # the stub was read


def test_a_class_page_names_the_bases_it_inherits_from():
    # The inherited members below carry the base's own path, which is the only
    # signal today that the class has a base at all. Naming it makes the page
    # say where those entries come from and what to pull for the base itself.
    entry = introspect.entry_for("vassi.trajectory.Schema")
    assert entry.bases == ["vassi.columnar_store.Schema"]


def test_a_class_with_no_documented_base_names_none():
    # Protocol, Generic and ABC resolve outside the package; they are not bases
    # a reader can pull, so they stay off the header.
    assert introspect.entry_for("vassi.containers.dataset.Dataset").bases == []


def test_a_re_exported_symbol_resolves_from_the_path_it_is_re_exported_at():
    # vassi.optimization re-exports the interface of a classifier from the public
    # module that declares it, and the page names that module.
    entry = introspect.entry_for("vassi.optimization.Classifier")
    assert entry.dotted_path == "vassi.containers.protocols.Classifier"
    assert entry.docstring is not None


def test_a_re_exporting_module_lists_the_symbols_it_re_exports():
    # vassi.optimization is a facade: its __init__ declares nothing and re-exports
    # its whole public surface, so without this the page lists no symbols at all.
    names = _leaf_names(introspect.entry_for("vassi.optimization"))
    assert SCORER_NAMES <= names
    assert {
        "KFoldExperiment",
        "OneClassifierPerTarget",
        "ParamsPipeline",
        "SharedTreesClassifier",
        "run_optuna_hyperparameter_search",
    } <= (names)


def test_the_multi_target_module_lists_its_classes_and_both_forms_of_target():
    entry = introspect.entry_for("vassi.containers.multi_target")
    assert _leaf_names(entry) == {"MultiTargetDataset", "PredictedMultiTargetDataset"}
    target = introspect.entry_for(
        "vassi.containers.multi_target.MultiTargetDataset.target"
    )
    # one signature with predictions, one without
    assert len(target.signatures) == 2


def test_a_re_exported_submodule_is_not_listed_as_a_member():
    # Expanding a package into its submodules is what `recurse` is for; doing it
    # from the re-export list would expand every package unasked.
    names = _leaf_names(introspect.entry_for("vassi.containers"))
    assert "dataset" not in names
    assert "columnar_store" not in names


def test_the_top_level_package_is_a_document_target():
    entry = introspect.entry_for("vassi")
    assert entry.kind == "module"
    # The full path, not the leaf: document is declared in the private
    # vassi._document, and the whole point of keeping the re-export path is that
    # the page names one a reader can import. A leaf-name check passes either way.
    assert [member.dotted_path for member in entry.members] == ["vassi.document"]


def test_a_module_lists_its_interfaces_in_the_order_of_the_source():
    entry = introspect.entry_for("vassi.containers.protocols")
    assert [member.dotted_path for member in entry.members] == [
        "vassi.containers.protocols.Classifier",
        "vassi.containers.protocols.SamplingFn",
        "vassi.containers.protocols.WeightingFn",
        "vassi.containers.protocols.MultiTargetClassifier",
        "vassi.containers.protocols.MultiTargetSamplingFn",
        "vassi.containers.protocols.per_category_weighting",
        "vassi.containers.protocols.ensure_valid_classifier",
        "vassi.containers.protocols.OverlapPriority",
    ]


def test_every_path_a_class_page_prints_pulls_its_own_page():
    # The contract the bundle states: the path printed for a symbol is the path
    # that pulls it. An agent that indexes the page can pull a method by name.
    entry = introspect.entry_for("vassi.containers.protocols.Classifier")
    assert entry.dotted_path == "vassi.containers.protocols.Classifier"
    for member in entry.members:
        assert introspect.entry_for(member.dotted_path).dotted_path == (
            member.dotted_path
        )


def test_a_re_export_whose_home_is_pullable_keeps_the_declaring_path():
    # The reroot is the exception, not the rule: vassi.optimization.pipeline is
    # importable and pullable, so its symbols stay documented where they live.
    entry = introspect.entry_for("vassi.optimization.ParamsPipeline")
    assert entry.dotted_path == "vassi.optimization.pipeline.ParamsPipeline"


def test_an_incidental_import_is_not_a_re_export():
    # A module that imports a name for its own use has not published it. Only
    # __all__ membership and the redundant-alias stub form count.
    with pytest.raises(ValueError, match="not found"):
        _ = introspect.entry_for("vassi.optimization.search.Path")


def test_first_sentence_stops_at_first_period():
    doc = "Directed segment between two static reference points.\n\nMore prose."
    assert (
        introspect.first_sentence(doc)
        == "Directed segment between two static reference points."
    )


def test_first_sentence_handles_none():
    assert introspect.first_sentence(None) == ""


@pytest.mark.parametrize(
    "path,kind",
    [
        ("vassi.trajectory.Schema.timestamp_key", "property"),
        ("vassi.columnar_store.dtype.DType.float64", "staticmethod"),
        ("vassi.trajectory.Schema.from_store_schema", "classmethod"),
        ("vassi.columnar_store.Schema.keys", "method"),
        ("vassi.containers.scoring.f1_score", "function"),
    ],
)
def test_a_decorator_that_says_how_a_member_is_reached_becomes_its_kind(
    path: str, kind: str
) -> None:
    assert introspect.entry_for(path).kind == kind


_PROPERTIES_SOURCE = """
class C:
    @property
    def annotated(self) -> int: ...
    @property
    def bare(self): ...
"""


def test_a_member_records_only_a_return_type_its_stub_declares() -> None:
    # The signature spells an absent annotation as ``-> None``, which a header
    # rendering the type on its own must not repeat as a declared type.
    cls = ast.parse(_PROPERTIES_SOURCE).body[0]
    assert isinstance(cls, ast.ClassDef)
    by_path = _by_path(
        introspect._collect_callables(  # pyright: ignore[reportPrivateUsage]
            cls.body, in_class=True, prefix="m.C", resolutions={}
        )
    )
    assert by_path["m.C.annotated"].returns == "int"
    assert by_path["m.C.bare"].returns is None
    assert by_path["m.C.bare"].signatures == ["bare(self) -> None"]


_TYPE_VARIABLE_SOURCE = """
T = TypeVar("T", bound="Expression")
_T = TypeVar("_T", bound="Expression")

def public(value: T) -> T: ...
def private(value: _T) -> _T: ...
"""


def test_only_a_private_type_variable_is_replaced_by_its_bound() -> None:
    # A public type variable is a name the package documents, and its bound
    # would drop the same-type-in, same-type-out link. A private one has no
    # page to look the name up on.
    tree = ast.parse(_TYPE_VARIABLE_SOURCE)
    by_path = _by_path(
        introspect._collect_callables(  # pyright: ignore[reportPrivateUsage]
            tree.body,
            in_class=False,
            prefix="m",
            resolutions=introspect._type_resolutions(tree),  # pyright: ignore[reportPrivateUsage]
        )
    )
    assert by_path["m.public"].signatures == ["public(value: T) -> T"]
    assert by_path["m.private"].signatures == [
        "private(value: Expression) -> Expression"
    ]


@pytest.mark.parametrize(
    ("declaration", "meaning"),
    [
        ('_T = TypeVar("_T", int, str)', "int | str"),
        ('_T = TypeVar("_T", int, str, default=int)', "int"),
        (
            "_T = np.ndarray[Any, _D]\n_D = np.dtype[int]",
            "np.ndarray[Any, np.dtype[int]]",
        ),
        ("type _T = int | _U\ntype _U = str | int", "int | str"),
        ("type _T = list[_T]", "list[_T]"),
        ("_T = 5", "_T"),
    ],
    ids=["constraints", "default", "nested", "chained", "recursive", "no_type"],
)
def test_a_private_type_is_replaced_by_the_type_it_means(
    declaration: str, meaning: str
) -> None:
    tree = ast.parse(f"{declaration}\ndef call(value: _T) -> None: ...")
    (entry,) = introspect._collect_callables(  # pyright: ignore[reportPrivateUsage]
        tree.body,
        in_class=False,
        prefix="m",
        resolutions=introspect._type_resolutions(tree),  # pyright: ignore[reportPrivateUsage]
    )
    assert entry.signatures == [f"call(value: {meaning}) -> None"]


def test_a_property_records_the_type_the_stub_declares_for_it() -> None:
    assert introspect.entry_for("vassi.trajectory.Schema.timestamp_key").returns == (
        "str | None"
    )


def test_dataclass_page_carries_the_constructor_its_fields_define() -> None:
    # A dataclass declares no __init__ in source, so a page built from the
    # AST would show no constructor and no defaults; the fields define one.
    entry = introspect.entry_for("vassi.optimization.metrics.MetricsSpec")
    init = next(m for m in entry.members if m.dotted_path.endswith(".__init__"))
    assert init.kind == "method"
    assert len(init.signatures) == 1
    signature = init.signatures[0]
    assert signature.startswith("__init__(self, *, stages: bool = False, ")
    assert "per_fold: bool = False" in signature
    assert "levels: " in signature
    assert signature.endswith(") -> None")
