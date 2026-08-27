"""Dashboard access rules shared by navigation and tests."""

from typing import Literal

AccessMode = Literal["steam", "guest"]


def resolve_access_mode(steam_id64: int | None, requested_mode: str | None) -> AccessMode | None:
    """Return the effective mode, always preferring a verified Steam identity."""
    if steam_id64:
        return "steam"
    if requested_mode == "guest":
        return "guest"
    return None


def steam_features_enabled(steam_id64: int | None, requested_mode: str | None) -> bool:
    """My matches and friend games require verified Steam authentication."""
    return resolve_access_mode(steam_id64, requested_mode) == "steam"
