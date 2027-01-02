# Docstrings

Docstrings are for scientists who know Python and numpy. They do not know Rust or compilers.
Leave out words such as PyO3, trait, reference count and zero-copy.

A docstring says what a caller has to know, and what differs from the expected behavior.
Check each statement in the code. Say what a function does not do only if users would
otherwise get a wrong result. Do not name source files or lines.

`just docs` builds the pages with the changed docstrings.

## Example of a docstring

From `python/vassi/trajectory/view/__init__.pyi`:

```python
def slice(self, start: int, stop: int) -> Self:
    """Select the rows ``[start, stop)`` by position.

    The positions are those in the
    :term:`logical row space <Logical row space>` of this view, which
    numbers its rows from 0. No column data is copied.

    Args:
        start: Position of the first row.
        stop: Position after the last row.

    Returns:
        A new :class:`~vassi.trajectory.view.TimestampedView` with
        ``stop - start`` rows. For a
        :class:`~vassi.trajectory.view.SortedTimestampedView` or a trajectory, the
        result has the same type as this view.

    Raises:
        ValueError: If ``start`` or ``stop`` is outside ``[0, len(view)]``,
            or if ``start > stop``.

    Example:
        >>> from vassi.doc_fixtures.trajectory import multi_subject_timestamped_view
        >>> view = multi_subject_timestamped_view()
        >>> view
        TimestampedView(len=24, keys=["keypoints", "sequence", "subject_id", "timestamp"])
        >>> view.slice(0, 8)
        TimestampedView(len=8, keys=["keypoints", "sequence", "subject_id", "timestamp"])
    """
```

## First sentence

- A function starts with a verb in the imperative: "Select the rows", without "This function"
  or "Selects".
- A property or a class starts with a noun: "Start boundaries as a numpy array."
- It is one sentence, if possible with 80 characters or less.
- The first sentence of a package or module is also its description in the index of the
  reference.

## Sections

The sections have the style of Google and this order. Leave out a section without content.

| Section | Contents |
|---|---|
| description | what the first sentence does not say |
| `Attributes:` | the fields of a dataclass, in the docstring of the class |
| `Args:` | every argument, without its type. Name a default only if its effect is not clear |
| `Returns:` or `Yields:` | the returned value, without its type. Name the elements of a tuple |
| `Raises:` | the errors that a caller can avoid or handle, with one entry for each reason |
| `Example:` | see below |
| `Note:` | something that can surprise readers |
| `Warning:` | something that leads to a wrong result without an error, or to lost data |
| `See Also:` | links to related functions |

If a module, class or method needs an optional package, a `Note:` says so in this form: "This
module needs ``scikit-learn``, which is part of the extra ``classifiers`` of vassi. Install it
with ``pip install "vassi[classifiers]"``." If most of a module needs the package, only the
docstring of the module has the note. An inherited method does not repeat it.

The page takes the types from the signature. A property does not have sections.

## Classes

- The docstring of the class says what an object represents and what is true for all
  its methods. Its example creates an object.
- `Args:` and `Raises:` of the constructor are in the docstring of `__init__`. The page shows
  both docstrings together.
- The pages leave out methods such as `__len__`, `__iter__`, `__eq__`, `__hash__` and
  `__repr__`. Describe them in the docstring of the class, for example "``len(table)``
  returns the number of rows".
- Describe an inherited method once, in the parent class. If a subclass only returns another
  type, one sentence is enough, such as "Inherited from
  :meth:`~vassi.trajectory.trajectory.TrajectoryView.slice`, returning a
  :class:`~vassi.trajectory.trajectory.CompleteTrajectoryView`."

## Links

- Write each documented name as a link with its full path, such as
  ``:meth:`~vassi.trajectory.view.TimestampedView.slice` ``. The `~` shows only the last
  part. The roles are `:mod:`, `:class:`, `:meth:`, `:func:`, `:attr:` and `:exc:`.
- Write numpy types as ``:class:`np.float64 <numpy.float64>` ``. If the signature does not
  name the type of an array, describe only its shape.
- Arguments, values, expressions and file names are code between double backticks. Do not
  mention `self`. Write "this view" or "this table".
- Link a term of the glossary where a docstring first uses it, and explain it in the same
  sentence: "a :term:`dyad <Dyad>`, an ordered pair of two individuals". The first sentence
  of a package does not need the explanation. If a term is missing, add it to
  `docs/GLOSSARY.rst`.
- Write formulas with `:math:`. Do not use Markdown.

`python/tests/test_docs_pages.py` fails if a link does not lead to a page.

## Examples

Every public function, method and class has an example. Properties, methods that only return a
stored value and inherited methods do not need one.

- `python/tests/test_docstring_examples.py` runs each example by itself, in an empty folder,
  and compares the output.
- Aim for at most 12 lines. An example can have 25 if it creates an object of the described
  class, or if it prints a table before and after a change.
- It starts with its imports and uses all of them. A line has at most 88 characters.
- It takes its data from `vassi.doc_fixtures`. The example of a class creates the object
  itself, and can take the input for it from there.
- It shows what the function does with the data. Do not use `assert`, and do not show only
  the type of the result.
- Convert a numpy number with `float()` or `int()`, which prints `1.0` in place of
  `np.float64(1.0)`. Leave out a `dtype` that is the default.
- An example that trains a classifier uses few samples and small settings. Say in a comment
  that real data need larger ones.

## Functions in `vassi.doc_fixtures`

- Each module belongs to the package with the same name.
- A function name says what the object is and what is special about it, such as
  `dataset_two_cages`. It does not name a published dataset.
- A function creates its data without files, returns the same data in every call, and
  returns a new object each time.
- Its example shows the code of the function. Change both together.

`python/tests/test_doc_fixtures_contract.py` checks the names and the new objects.
