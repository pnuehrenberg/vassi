def normalized(displacement: str) -> str:
    """The fully expanded name of a displacement divided by its own length."""
    return f"{displacement} / magnitude({displacement})"
