"""WF #26 Rev 2 Precheck Multi-Scale & MHSS v4 package.

Intentionally avoids eager imports of ``multiscale_arms``, ``oracle_and_stats``,
``precheck_v3``, or ``torch`` so parallel packages (26A, 26B, 26C) remain
independently importable with ``torch_on_import == False``.
"""

__version__ = "4.0.0"

__all__ = ["__version__"]
