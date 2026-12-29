"""Lists of the functions, methods and properties that a config file can use.

The lists are meant for tests that compare the interpreter of config files with
the installed package. You do not need them to compute features.

A :term:`config file <Config file>`, a description of features in Python syntax,
is read by an interpreter. The functions, methods and properties that a config can
use are registered in the interpreter, and this module lists them. A config can
also use the builtins :class:`float`, :class:`range` and :class:`slice` and the
call ``StaticScalar.constant(...)``. They are not in the lists. The order of the
lists is not fixed.

The module has these functions:

- :func:`~vassi.postural_features.testing.registered_config_functions` lists the
  functions, each with the module from which a config file imports it.
- :func:`~vassi.postural_features.testing.registered_config_methods` lists the methods,
  each with the kind of object that has the method.
- :func:`~vassi.postural_features.testing.registered_config_properties` lists the
  properties, each with the kind of object that has the property.
- :func:`~vassi.postural_features.testing.registered_config_function_params` and
  :func:`~vassi.postural_features.testing.registered_config_method_params` add the names
  of the parameters that can be given by position or by name.
- :func:`~vassi.postural_features.testing.registered_config_function_keywords` and
  :func:`~vassi.postural_features.testing.registered_config_method_keywords` add the
  names of the parameters that can only be given by name. They come after ``*``
  in the signature. A keyword that is in neither of the two lists raises an error
  before the function or method is called.

The first three functions return pairs. The ``*_params`` and ``*_keywords``
functions return triples with the parameter names as the last element.
"""

def registered_config_functions() -> list[tuple[str, str]]:
    """List the functions that a config file can call.

    An entry ``(name, module)`` consists of the name of the function and the module
    from which a :term:`config file <Config file>`, a description of features in
    Python syntax, imports it. The module is :mod:`vassi.postural_features`,
    :mod:`vassi.postural_features.common`,
    :mod:`vassi.postural_features.expressions.temporal` or
    :mod:`vassi.postural_features.expressions.static`. The name is the first element
    here. In the entries for methods and properties, the kind of object is the
    first. The order of the entries is not fixed.

    Returns:
        A list with one pair ``(name, module)`` per function.

    Example:
        >>> from vassi.postural_features.testing import registered_config_functions
        >>> functions = registered_config_functions()
        >>> ("distance", "vassi.postural_features.common") in functions
        True
        >>> sorted({module for _, module in functions})  # doctest: +NORMALIZE_WHITESPACE
        ['vassi.postural_features', 'vassi.postural_features.common',
         'vassi.postural_features.expressions.static',
         'vassi.postural_features.expressions.temporal']
    """
    ...

def registered_config_methods() -> list[tuple[str, str]]:
    """List the methods that a config file can call.

    An entry ``(receiver_kind, name)`` consists of the kind of object that has the
    method and the name of the method, as in ``vector.magnitude()`` in a
    :term:`config file <Config file>`, a description of features in Python syntax.
    The kind is ``"Expr"`` for any expression (a point, a vector or a scalar),
    ``"Segment"`` for a :class:`~vassi.postural_features.common.Segment`, and
    ``"Layout"`` for a :class:`~vassi.postural_features.Layout`. The order of the entries
    is not fixed.

    Returns:
        A list with one pair ``(receiver_kind, name)`` per method.

    Example:
        >>> from vassi.postural_features.testing import registered_config_methods
        >>> methods = registered_config_methods()
        >>> ("Expr", "magnitude") in methods
        True
        >>> sorted({receiver for receiver, _ in methods})
        ['Expr', 'Layout', 'Segment']
    """
    ...

def registered_config_properties() -> list[tuple[str, str]]:
    """List the properties that a config file can read.

    An entry ``(receiver_kind, name)`` consists of the kind of object that has the
    property and the name of the property, as in ``segment.origin`` in a
    :term:`config file <Config file>`, a description of features in Python syntax.
    A property is written without parentheses, as in Python. The kind is
    ``"Expr"`` for any expression (a point, a vector or a scalar), ``"Segment"``
    for a :class:`~vassi.postural_features.common.Segment`, and ``"Layout"`` for a
    :class:`~vassi.postural_features.Layout`. The order of the entries is not fixed.

    Returns:
        A list with one pair ``(receiver_kind, name)`` per property.

    Example:
        >>> from vassi.postural_features.testing import registered_config_properties
        >>> properties = registered_config_properties()
        >>> ("Segment", "origin") in properties
        True
        >>> sorted(properties)  # doctest: +NORMALIZE_WHITESPACE
        [('Expr', 'cardinality'), ('Layout', 'cardinality'), ('Layout', 'entry_names'),
         ('Segment', 'cardinality'), ('Segment', 'origin'), ('Segment', 'target')]
    """
    ...

def registered_config_function_params() -> list[tuple[str, str, list[str]]]:
    """List the parameters of each config function that can be given by position or by name.

    An entry ``(name, module, params)`` starts with the name of the function and
    the module from which a :term:`config file <Config file>`, a description of
    features in Python syntax, imports it. ``params`` contains the names of these
    parameters in the order of the documented signature. Parameters after ``*`` in
    the signature (such as ``cross``, ``windows`` and ``fill``) can only be given
    by name and are not included. The order of the entries is not fixed.

    Returns:
        A list with one triple ``(name, module, params)`` per function.

    Example:
        >>> from vassi.postural_features.testing import registered_config_function_params
        >>> params = dict((name, p) for name, _, p in registered_config_function_params())
        >>> params["distance"]
        ['from_', 'to']
        >>> params["velocity"]
        ['point']
    """
    ...

def registered_config_method_params() -> list[tuple[str, str, list[str]]]:
    """List the parameters of each config method that can be given by position or by name.

    An entry ``(receiver_kind, name, params)`` starts with the kind of object that
    has the method and the name of the method, as they are used in a
    :term:`config file <Config file>`, a description of features in Python syntax.
    The kind is ``"Expr"``, ``"Segment"`` or ``"Layout"``. ``params`` contains the
    names of these parameters in the order of the documented signature. The object
    itself and the parameters after ``*``, which can only be given by name, are
    not included. The order of the entries is not fixed.

    Returns:
        A list with one triple ``(receiver_kind, name, params)`` per method.

    Example:
        >>> from vassi.postural_features.testing import registered_config_method_params
        >>> methods = registered_config_method_params()
        >>> params = {(kind, name): names for kind, name, names in methods}
        >>> params[("Expr", "to")]
        ['target']
        >>> params[("Expr", "shift")]
        ['shifts']
    """
    ...

def registered_config_function_keywords() -> list[tuple[str, str, list[str]]]:
    """List the parameters of each config function that can only be given by name.

    An entry ``(name, module, keywords)`` starts with the name of the function and
    the module from which a :term:`config file <Config file>`, a description of
    features in Python syntax, imports it. ``keywords`` contains the names of the
    parameters after ``*`` in the documented signature. A keyword that is neither
    in this list nor in
    :func:`~vassi.postural_features.testing.registered_config_function_params` raises an
    error before the function is called. The order of the entries is not fixed.

    Returns:
        A list with one triple ``(name, module, keywords)`` per function.

    Example:
        >>> from vassi.postural_features.testing import registered_config_function_keywords
        >>> keywords = dict((n, k) for n, _, k in registered_config_function_keywords())
        >>> keywords["distance"]
        ['cross']
        >>> keywords["velocity"]
        ['windows', 'fill', 'cross']
    """
    ...

def registered_config_method_keywords() -> list[tuple[str, str, list[str]]]:
    """List the parameters of each config method that can only be given by name.

    An entry ``(receiver_kind, name, keywords)`` starts with the kind of object
    that has the method and the name of the method, as they are used in a
    :term:`config file <Config file>`, a description of features in Python syntax.
    The kind is ``"Expr"``, ``"Segment"`` or ``"Layout"``. ``keywords`` contains
    the names of the parameters after ``*`` in the documented signature. A keyword
    that is neither in this list nor in
    :func:`~vassi.postural_features.testing.registered_config_method_params` raises an
    error before the method is called. The order of the entries is not fixed.

    Returns:
        A list with one triple ``(receiver_kind, name, keywords)`` per method.

    Example:
        >>> from vassi.postural_features.testing import registered_config_method_keywords
        >>> keywords = dict((n, k) for _, n, k in registered_config_method_keywords())
        >>> keywords["min"]
        ['cross', 'exclude_nan']
        >>> keywords["absolute"]
        ['dim']
    """
    ...
