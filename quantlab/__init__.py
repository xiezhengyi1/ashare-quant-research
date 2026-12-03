"""quantlab -- frozen evaluation core for the A-share alpha research project.

Sub-packages
------------
``quantlab.core``
    Frozen interfaces: data IO, point-in-time universes, purged walk-forward CV,
    the friction-aware backtester and the significance metrics.  **Do not edit
    once frozen** -- every reported number depends on it.  Raise a request with
    the Lead instead.
``quantlab.alpha``
    Owned by alpha-lab: feature sets, label engineering, model wrappers and
    portfolio constructors.  Free to change.
"""

__all__ = ["config", "core"]
__version__ = "1.0.0-frozen"
