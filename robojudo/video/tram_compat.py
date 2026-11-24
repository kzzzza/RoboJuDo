"""Load the pinned legacy SMPL dependency under Python 3.11 and NumPy 1.26."""

import importlib
import inspect
import sys

import numpy as np


def import_legacy_chumpy():
    """Supply removed aliases only while importing Chumpy 0.70."""
    if "chumpy" in sys.modules:
        return sys.modules["chumpy"]

    aliases = dict(bool=bool, int=int, float=float, complex=complex, object=object, unicode=str, str=str)
    added = [name for name in aliases if name not in vars(np)]
    add_argspec = not hasattr(inspect, "getargspec")
    try:
        for name in added:
            setattr(np, name, aliases[name])
        if add_argspec:
            # Chumpy 0.70 only uses .args or element zero of this result.
            inspect.getargspec = inspect.getfullargspec
        return importlib.import_module("chumpy")
    finally:
        if add_argspec:
            del inspect.getargspec
        for name in added:
            delattr(np, name)
