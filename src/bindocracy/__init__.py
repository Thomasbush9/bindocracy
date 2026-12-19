"""bindocracy -- run many binder-design models from one place."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bindocracy")
except PackageNotFoundError:
    __version__ = "uninstalled"
