"""Patch-aware hero meta, ally synergy, and enemy counter features."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

DRAFT_FEATURE_NAMES = (
    "draft_radiant_meta_win_rate",
    "draft_dire_meta_win_rate",
    "draft_meta_win_rate_diff",
    "draft_radiant_synergy",
    "draft_dire_synergy",
    "draft_synergy_diff",
    "draft_radiant_counter_advantage",
    "draft_dire_counter_advantage",
    "draft_counter_advantage_diff",
    "draft_stats_coverage",
)


def _is_radiant(player: Mapping[str, Any]) -> bool:
    if "isRadiant" in player:
        return bool(player["isRadiant"])
    if "is_radiant" in player:
        return bool(player["is_radiant"])
    try:
        return int(player.get("player_slot", 128)) < 128
    except (TypeError, ValueError):
        return False


def match_draft(match: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    """Extract unique Radiant and Dire hero IDs from a raw match or snapshot."""
    players = match.get("players")
    if isinstance(players, (list, tuple, np.ndarray)):
        radiant = [
            int(player.get("hero_id", 0) or 0)
            for player in players
            if isinstance(player, Mapping) and _is_radiant(player)
        ]
        dire = [
            int(player.get("hero_id", 0) or 0)
            for player in players
            if isinstance(player, Mapping) and not _is_radiant(player)
        ]
    else:
        radiant = [int(value or 0) for value in match.get("radiant_team", [])]
        dire = [int(value or 0) for value in match.get("dire_team", [])]
        if not radiant and not dire:
            radiant = [int(match.get(f"radiant_hero_{slot}", 0) or 0) for slot in range(5)]
            dire = [int(match.get(f"dire_hero_{128 + slot}", 0) or 0) for slot in range(5)]
    return (
        list(dict.fromkeys(hero for hero in radiant if hero))[:5],
        list(dict.fromkeys(hero for hero in dire if hero))[:5],
    )


class DraftStats:
    """Smoothed draft statistics learned only from an allowed reference split."""

    def __init__(self, prior_games: float = 100.0) -> None:
        self.prior_games = float(prior_games)
        self.hero: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
        self.ally: dict[tuple[int, int, int], list[int]] = defaultdict(lambda: [0, 0])
        self.enemy: dict[tuple[int, int, int], list[int]] = defaultdict(lambda: [0, 0])

    @staticmethod
    def _patch(match: Mapping[str, Any]) -> int:
        try:
            return int(match.get("patch") or 0)
        except (TypeError, ValueError):
            return 0

    def fit(self, matches: pd.DataFrame | Iterable[Mapping[str, Any]]) -> "DraftStats":
        records = matches.to_dict("records") if isinstance(matches, pd.DataFrame) else matches
        for match in records:
            radiant, dire = match_draft(match)
            if len(radiant) != 5 or len(dire) != 5 or match.get("radiant_win") is None:
                continue
            patch = self._patch(match)
            radiant_win = int(bool(match["radiant_win"]))
            for scope in dict.fromkeys((patch, 0)):
                self._add_team(scope, radiant, radiant_win)
                self._add_team(scope, dire, 1 - radiant_win)
                for hero in radiant:
                    for opponent in dire:
                        self._add(self.enemy, (scope, hero, opponent), radiant_win)
                        self._add(self.enemy, (scope, opponent, hero), 1 - radiant_win)
        return self

    @staticmethod
    def _add(store: dict, key: tuple, won: int) -> None:
        store[key][0] += 1
        store[key][1] += int(won)

    def _add_team(self, patch: int, heroes: list[int], won: int) -> None:
        for hero in heroes:
            self._add(self.hero, (patch, hero), won)
        for first, second in combinations(sorted(heroes), 2):
            self._add(self.ally, (patch, first, second), won)

    def _counts(self, store: dict, patch: int, key: tuple[int, ...]) -> tuple[int, int, int]:
        exact = store.get((patch, *key)) if patch else None
        scope = patch if exact and exact[0] else 0
        games, wins = store.get((scope, *key), (0, 0))
        return int(games), int(wins), scope

    def _rate(
        self,
        store: dict,
        patch: int,
        key: tuple[int, ...],
        *,
        exclude_win: int | None = None,
    ) -> tuple[float, float]:
        games, wins, _ = self._counts(store, patch, key)
        if exclude_win is not None and games:
            games -= 1
            wins -= int(exclude_win)
        rate = (wins + self.prior_games * 0.5) / (games + self.prior_games)
        coverage = games / (games + self.prior_games)
        return float(rate), float(coverage)

    def features_for_draft(
        self,
        radiant: list[int],
        dire: list[int],
        *,
        patch: int = 0,
        radiant_win: bool | None = None,
    ) -> dict[str, float]:
        """Build aggregate draft features; outcome enables training leave-one-out."""
        if len(radiant) != 5 or len(dire) != 5:
            return {name: 0.0 for name in DRAFT_FEATURE_NAMES}
        team_rates: dict[str, float] = {}
        team_synergy: dict[str, float] = {}
        coverages: list[float] = []
        outcomes = {
            "radiant": int(radiant_win) if radiant_win is not None else None,
            "dire": 1 - int(radiant_win) if radiant_win is not None else None,
        }
        for name, heroes in (("radiant", radiant), ("dire", dire)):
            hero_rates = []
            for hero in heroes:
                rate, coverage = self._rate(self.hero, patch, (hero,), exclude_win=outcomes[name])
                hero_rates.append(rate)
                coverages.append(coverage)
            team_rates[name] = float(np.mean(hero_rates))

            advantages = []
            for first, second in combinations(sorted(heroes), 2):
                pair_rate, coverage = self._rate(
                    self.ally, patch, (first, second), exclude_win=outcomes[name]
                )
                first_rate, _ = self._rate(self.hero, patch, (first,), exclude_win=outcomes[name])
                second_rate, _ = self._rate(self.hero, patch, (second,), exclude_win=outcomes[name])
                advantages.append(pair_rate - (first_rate + second_rate) / 2.0)
                coverages.append(coverage)
            team_synergy[name] = float(np.mean(advantages))

        counters = {"radiant": [], "dire": []}
        for hero in radiant:
            for opponent in dire:
                radiant_rate, coverage = self._rate(
                    self.enemy,
                    patch,
                    (hero, opponent),
                    exclude_win=outcomes["radiant"],
                )
                dire_rate, _ = self._rate(
                    self.enemy,
                    patch,
                    (opponent, hero),
                    exclude_win=outcomes["dire"],
                )
                expected = (
                    0.5
                    + (
                        self._rate(self.hero, patch, (hero,), exclude_win=outcomes["radiant"])[0]
                        - self._rate(self.hero, patch, (opponent,), exclude_win=outcomes["dire"])[0]
                    )
                    / 2.0
                )
                counters["radiant"].append(radiant_rate - expected)
                counters["dire"].append(dire_rate - (1.0 - expected))
                coverages.append(coverage)

        radiant_counter = float(np.mean(counters["radiant"]))
        dire_counter = float(np.mean(counters["dire"]))
        return {
            "draft_radiant_meta_win_rate": team_rates["radiant"],
            "draft_dire_meta_win_rate": team_rates["dire"],
            "draft_meta_win_rate_diff": team_rates["radiant"] - team_rates["dire"],
            "draft_radiant_synergy": team_synergy["radiant"],
            "draft_dire_synergy": team_synergy["dire"],
            "draft_synergy_diff": team_synergy["radiant"] - team_synergy["dire"],
            "draft_radiant_counter_advantage": radiant_counter,
            "draft_dire_counter_advantage": dire_counter,
            "draft_counter_advantage_diff": radiant_counter - dire_counter,
            "draft_stats_coverage": float(np.mean(coverages)) if coverages else 0.0,
        }

    def transform(self, matches: pd.DataFrame, *, leave_one_out: bool = False) -> pd.DataFrame:
        rows = []
        for match in matches.to_dict("records"):
            radiant, dire = match_draft(match)
            rows.append(
                self.features_for_draft(
                    radiant,
                    dire,
                    patch=self._patch(match),
                    radiant_win=bool(match["radiant_win"]) if leave_one_out else None,
                )
            )
        return pd.DataFrame(rows, index=matches.index)

    def to_dict(self) -> dict[str, Any]:
        def encode(store: dict) -> dict[str, list[int]]:
            return {":".join(map(str, key)): list(value) for key, value in store.items()}

        return {
            "schema_version": 1,
            "prior_games": self.prior_games,
            "hero": encode(self.hero),
            "ally": encode(self.ally),
            "enemy": encode(self.enemy),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DraftStats":
        result = cls(float(value.get("prior_games", 100.0)))
        for name in ("hero", "ally", "enemy"):
            store = getattr(result, name)
            for key, counts in value.get(name, {}).items():
                store[tuple(int(part) for part in key.split(":"))] = [
                    int(counts[0]),
                    int(counts[1]),
                ]
        return result
