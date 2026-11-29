from pathlib import Path

def get_version():
    if (Path(__file__).parent / "_version.py").exists():
        try:
            from ._version import __version__  # noqa F401
            return __version__
        except (ImportError, SyntaxError):
            pass
    return "2.1.0"

SRC = Path(__file__).parents[1]

__version__ = get_version()