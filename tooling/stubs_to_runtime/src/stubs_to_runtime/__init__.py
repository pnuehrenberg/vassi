"""Generate the runtime signatures and docstrings of vassi from its .pyi stubs.

``python -m stubs_to_runtime python/vassi`` writes ``_signatures.py`` and
``_docstrings.py`` beside every stub. With the option ``--check``, it only compares
them with the stubs. ``vassi/_signature_patches.py`` applies both files at import.

The generator reads the stubs as text and does not import vassi. It therefore also
works if the generated files do not fit the compiled module.
"""
