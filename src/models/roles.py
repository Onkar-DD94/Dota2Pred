"""Auditable Dota 2 position inference for OpenDota player records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping

ROLES = ("carry", "mid", "offlane", "support", "hard_support")


@dataclass(frozen=True)
class RoleAssignment:
    """One player's inferred position and the evidence behind it."""

    player: Dict[str, Any]
    confidence: float
    source: str


def _number(player: Mapping[str, Any], *keys: str) -> float:
    for key in keys:
        value = player.get(key)
        if value is None:
            continue
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    return 0.0


def _farm_score(player: Mapping[str, Any]) -> float:
    """Rank farm priority; caps only protect inference from corrupt outliers."""
    last_hits = min(_number(player, "last_hits"), 1_500.0)
    net_worth = min(_number(player, "net_worth", "gold"), 100_000.0)
    gpm = min(_number(player, "gold_per_min", "gpm"), 2_500.0)
    xpm = min(_number(player, "xp_per_min", "xpm"), 2_500.0)
    return last_hits * 6.0 + net_worth / 10.0 + gpm * 2.0 + xpm


def _support_score(player: Mapping[str, Any]) -> float:
    wards = _number(player, "obs_placed") + _number(player, "sen_placed") * 1.25
    purchases = (
        _number(player, "purchase_ward_observer")
        + _number(player, "purchase_ward_sentry") * 1.25
        + _number(player, "purchase_smoke_of_deceit")
        + _number(player, "purchase_dust") * 0.5
    )
    return wards * 20.0 + purchases * 12.0 + _number(player, "assists")


def _lane_role(player: Mapping[str, Any]) -> int | None:
    try:
        value = int(player.get("lane_role"))
        return value if value in (1, 2, 3, 4) else None
    except (TypeError, ValueError):
        return None


def infer_team_roles(
    players: Iterable[Mapping[str, Any]],
    *,
    signal_scope: str = "final",
    allow_performance_fallback: bool = True,
) -> Dict[str, RoleAssignment]:
    """Assign each of five teammates to one unique role.

    OpenDota lane roles are lane classifications, not authoritative positions.
    They seed core assignments; farm and support activity resolve lane partners and
    missing fields. ``signal_scope`` records whether performance signals came from
    a live snapshot or final data so downstream audits can detect leakage.
    """
    team = [dict(player) for player in players if isinstance(player, Mapping)][:5]
    if not team:
        return {}

    assigned: Dict[str, RoleAssignment] = {}
    used: set[int] = set()

    def available() -> list[int]:
        return [index for index in range(len(team)) if index not in used]

    def assign(role: str, index: int, confidence: float, source: str) -> None:
        assigned[role] = RoleAssignment(team[index], confidence, source)
        used.add(index)

    # 1=safe lane, 2=mid, 3=off lane in OpenDota lane-role output. A lane
    # partner is resolved by farm priority rather than being mistaken for a core.
    for role, lane in (("mid", 2), ("carry", 1), ("offlane", 3)):
        candidates = [i for i in available() if _lane_role(team[i]) == lane]
        if candidates:
            best = max(candidates, key=lambda i: (_farm_score(team[i]), -i))
            assign(role, best, 0.90 if role == "mid" else 0.82, "opendota_lane")

    # Missing core lanes are necessarily less certain. This fallback is disabled
    # for pre-match requests where no time-bounded observations exist.
    if allow_performance_fallback:
        for role in ("carry", "mid", "offlane"):
            if role not in assigned and available():
                best = max(available(), key=lambda i: (_farm_score(team[i]), -i))
                assign(role, best, 0.38, f"{signal_scope}_performance")

    remaining = available()
    if remaining:
        hard = max(
            remaining,
            key=lambda i: (_support_score(team[i]) - _farm_score(team[i]) / 200.0, -i),
        )
        source = (
            "opendota_lane" if _lane_role(team[hard]) is not None else f"{signal_scope}_performance"
        )
        assign("hard_support", hard, 0.72 if source == "opendota_lane" else 0.42, source)
    if available():
        soft = max(available(), key=lambda i: (_support_score(team[i]), -_farm_score(team[i]), -i))
        source = (
            "opendota_lane" if _lane_role(team[soft]) is not None else f"{signal_scope}_performance"
        )
        assign("support", soft, 0.68 if source == "opendota_lane" else 0.40, source)

    return assigned


def annotate_players_with_roles(
    players: Iterable[Mapping[str, Any]], *, signal_scope: str = "final"
) -> list[Dict[str, Any]]:
    """Return copied player records containing role label, confidence and source."""
    copied = [dict(player) for player in players if isinstance(player, Mapping)]

    def is_radiant(player: Mapping[str, Any]) -> bool:
        if "isRadiant" in player:
            return bool(player["isRadiant"])
        if "is_radiant" in player:
            return bool(player["is_radiant"])
        try:
            return int(player.get("player_slot", 128)) < 128
        except (TypeError, ValueError):
            return False

    for radiant in (True, False):
        team_indices = [i for i, player in enumerate(copied) if is_radiant(player) == radiant][:5]
        assignments = infer_team_roles([copied[i] for i in team_indices], signal_scope=signal_scope)
        by_slot = {
            assignment.player.get("player_slot"): (role, assignment)
            for role, assignment in assignments.items()
        }
        for index in team_indices:
            role_assignment = by_slot.get(copied[index].get("player_slot"))
            if role_assignment is None:
                continue
            role, assignment = role_assignment
            copied[index]["role_label"] = role
            copied[index]["role_confidence"] = round(assignment.confidence, 3)
            copied[index]["role_source"] = assignment.source
    return copied
