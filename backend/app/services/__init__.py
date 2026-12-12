"""Services package for ResearchS."""

from importlib import import_module

__all__ = ["pdf_service", "summarization_service", "qa_service"]

_LAZY_EXPORTS = {
    "pdf_service": "app.services.pdf_service",
    "summarization_service": "app.services.summarization_service",
    "qa_service": "app.services.qa_service",
}


def __getattr__(name: str):
    """Defer heavy ML/TF-IDF service imports until explicitly accessed."""
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_path), name)
    globals()[name] = value
    return value
