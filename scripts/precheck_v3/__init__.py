"""WF #25 Rev 2 Precheck Flow Correlation v3 package.

Intentionally avoids eager imports of ``data_and_models`` and
``metrics_g1_v3`` so parallel packages (25A, 25B, 25C) remain independently
importable without pulling heavy runtime dependencies (e.g. torch) on import.
"""

__version__ = "3.0.0"

__all__ = ["__version__"]
