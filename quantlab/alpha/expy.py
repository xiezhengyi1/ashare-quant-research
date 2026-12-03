"""Environment bootstrap for alpha-lab scripts.

Must be imported *before* any other ``quantlab.alpha`` module in an entry script::

    from quantlab.alpha import expy          # noqa: F401  (handles sys.path)
    expy.bootstrap()

Why: the workspace root has a child directory literally named ``qlib`` holding the
qlib source checkout.  If the workspace root lands on ``sys.path`` before qlib is
imported, ``import qlib`` resolves to that un-initialised directory (namespace
package, ``__file__ is None``) and everything downstream explodes with
``ModuleNotFoundError``.  ``bootstrap()`` therefore imports qlib FIRST and only
then puts the workspace root on ``sys.path``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# quantlab/alpha/expy.py -> .../quantlab/alpha -> .../quantlab -> workspace root
ALPHA_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = ALPHA_DIR.parent.parent

CACHE_DIR = WORKSPACE_ROOT / "experiments" / "alpha_lab" / "_cache"
DEFAULT_PROVIDER_URI = WORKSPACE_ROOT / "data" / "qlib" / "cn_data"
PROVIDER_URI_V2 = WORKSPACE_ROOT / "data" / "qlib" / "cn_data_v2"


def bootstrap() -> Path:
    """Import the real qlib, then expose the workspace root for ``quantlab``."""
    root = str(WORKSPACE_ROOT)
    # 1) import qlib while the workspace root is NOT on sys.path
    import qlib  # noqa: F401  (side effect: resolves the editable install)

    qf = getattr(qlib, "__file__", None)
    if qf is None or "qlib" not in str(qf):
        raise RuntimeError(
            f"qlib resolved to a namespace package (__file__={qf!r}); "
            "the installed qlib is shadowed. Do not put the workspace root on "
            "sys.path before importing qlib."
        )
    # 2) now it is safe to expose the workspace root
    if root not in sys.path:
        sys.path.append(root)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return WORKSPACE_ROOT


_QLIB_INIT_KEY = None


def init_qlib(provider_uri: str | os.PathLike | None = None, region: str = "cn") -> str:
    """Idempotent qlib.init with an explicit provider_uri."""
    global _QLIB_INIT_KEY
    import qlib

    uri = str(Path(provider_uri) if provider_uri else DEFAULT_PROVIDER_URI)
    if _QLIB_INIT_KEY == uri:
        return uri
    qlib.init(
        provider_uri=uri,
        region=region,
        expression_cache=None,
        dataset_cache=None,
        kernels=1,
    )
    _QLIB_INIT_KEY = uri
    return uri


def resolve_path(p: str | os.PathLike) -> Path:
    """Resolve a possibly-relative path against the workspace root."""
    path = Path(p)
    if not path.is_absolute():
        path = WORKSPACE_ROOT / path
    return path
