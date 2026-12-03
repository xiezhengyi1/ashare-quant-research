"""alpha-lab: feature / label / model / portfolio research plugins.

Write scope: quantlab/alpha/** and experiments/alpha_lab/**.

IMPORTANT (qlib import shadowing): the workspace root contains a directory named
``qlib`` (the qlib source checkout) which shadows the *installed* qlib package if
the workspace root is placed on ``sys.path`` before qlib is imported.  Always do::

    import qlib                      # resolves via editable install
    sys.path.insert(0, WORKSPACE_ROOT)   # only AFTER qlib is imported

``quantlab.alpha.expy.bootstrap()`` implements this safely.
"""

__all__ = ["expy", "qdata", "labels", "features", "cv", "models", "portfolio", "backtest", "metrics", "runner"]
