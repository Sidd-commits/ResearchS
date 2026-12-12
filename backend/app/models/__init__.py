"""Transformer models package for ResearchS."""

from importlib import import_module

__all__ = ["bart_summarizer", "flan_t5_summarizer", "long_t5_summarizer"]

_LAZY_EXPORTS = {
    "bart_summarizer": "app.models.bart",
    "flan_t5_summarizer": "app.models.flan_t5",
    "long_t5_summarizer": "app.models.long_t5",
}


def __getattr__(name: str):
    """Defer model wrapper imports until explicitly accessed."""
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_path), name)
    globals()[name] = value
    return value
