"""Shared match-selection rules used by collection, training, and display."""

from typing import Any, Mapping

RANKED_LOBBY_TYPE = 7


def is_ranked_match(match: Mapping[str, Any]) -> bool:
    """Return whether OpenDota identifies the match as a ranked lobby."""
    try:
        return int(match.get("lobby_type")) == RANKED_LOBBY_TYPE
    except (TypeError, ValueError):
        return False
