"""Optional, fully isolated candidate-sourcing bonus feature.

Nothing outside this package imports it; nothing inside it imports the
interview harness.  See ``doc/bonus_sourcing.md`` for the pipeline and the
public-data boundaries.

This module uses PEP 420 namespace packages for ``bonus`` on purpose: the
package adds no root-level ``bonus/__init__.py`` so the only new tree is
``bonus/sourcing/``.
"""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["__version__"]
