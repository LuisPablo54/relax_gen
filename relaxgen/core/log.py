"""Package logger and opt-in console output for ``verbose`` runs."""

from __future__ import annotations

import logging
import sys

LOGGER = logging.getLogger("relaxgen")


def setup_verbose() -> None:
    """Make INFO messages of the ``relaxgen`` logger visible when logging is not configured."""
    own = [h for h in LOGGER.handlers if not isinstance(h, logging.NullHandler)]
    if not own and not logging.getLogger().handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[relaxgen] %(message)s"))
        LOGGER.addHandler(handler)
    if LOGGER.getEffectiveLevel() > logging.INFO:
        LOGGER.setLevel(logging.INFO)
