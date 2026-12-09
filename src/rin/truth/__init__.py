"""truth: a dataset's own labels filed as a run, one function per dataset format (D-42)."""

from rin.truth.jrdb import jrdb
from rin.truth.smartspaces import CLASSES, smartspaces

__all__ = ["CLASSES", "jrdb", "smartspaces"]
