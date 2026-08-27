"""Small server-side client for the Steam Web API."""

import os
from typing import Any, Dict, Iterable, List, Optional

import requests


class SteamAPI:
    """Fetch Steam profiles and public friend relationships using a Web API key."""

    BASE_URL = "https://api.steampowered.com"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.getenv("STEAM_WEB_API_KEY")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Dota2Pred/1.0 (Steam-connected dashboard)",
                "Accept": "application/json",
            }
        )

    def _get(self, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("STEAM_WEB_API_KEY is not configured")
        response = self.session.get(
            f"{self.BASE_URL}/{path.lstrip('/')}",
            params={**params, "key": self.api_key, "format": "json"},
            timeout=15,
        )
        response.raise_for_status()
        return response.json()

    def get_friend_ids(self, steam_id64: int) -> List[int]:
        data = self._get(
            "ISteamUser/GetFriendList/v1/",
            {"steamid": str(steam_id64), "relationship": "friend"},
        )
        return [
            int(friend["steamid"])
            for friend in data.get("friendslist", {}).get("friends", [])
            if friend.get("steamid")
        ]

    def get_player_summaries(self, steam_ids: Iterable[int]) -> List[Dict[str, Any]]:
        ids = list(dict.fromkeys(int(value) for value in steam_ids))
        players: List[Dict[str, Any]] = []
        for start in range(0, len(ids), 100):
            batch = ids[start : start + 100]
            if not batch:
                continue
            data = self._get(
                "ISteamUser/GetPlayerSummaries/v2/",
                {"steamids": ",".join(map(str, batch))},
            )
            players.extend(data.get("response", {}).get("players", []))
        return players
