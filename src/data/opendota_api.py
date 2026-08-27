import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import requests

from src.data.match_filters import is_ranked_match

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OpenDotaAPI:
    """OpenDota API client for fetching Dota 2 game data"""

    BASE_URL = "https://api.opendota.com/api"
    RATE_LIMIT_DELAY = 1.0  # unauthenticated API limit is 60 requests/minute

    def __init__(
        self,
        cache_dir: str = "./data/cache",
        api_key: str = None,
        api_key_provider: Optional[Callable[[], Optional[str]]] = None,
        rate_limiter: Optional[Callable[[], None]] = None,
    ):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Dota2Pred/1.0 (OpenDota data collector)",
                "Accept": "application/json",
                "Content-Signal": "search=yes, ai-train=no, use=reference",
            }
        )
        self.api_key = api_key or os.getenv("OPENDOTA_API_KEY")
        self.api_key_provider = api_key_provider
        if self.api_key or self.api_key_provider:
            self.RATE_LIMIT_DELAY = 0.2
        self.last_request_time = 0
        self.rate_limiter = rate_limiter
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _rate_limit(self):
        """Enforce rate limiting"""
        if self.rate_limiter is not None:
            self.rate_limiter()
            return
        elapsed = time.time() - self.last_request_time
        if elapsed < self.RATE_LIMIT_DELAY:
            time.sleep(self.RATE_LIMIT_DELAY - elapsed)
        self.last_request_time = time.time()

    def _get_cache_path(self, endpoint: str, params: Dict[str, Any]) -> Path:
        """Generate cache file path based on endpoint and params"""
        safe_endpoint = endpoint.strip("/").replace("/", "_")
        safe_params = {key: value for key, value in params.items() if key != "api_key"}
        cache_key = f"{safe_endpoint}_{json.dumps(safe_params, sort_keys=True)}.json"
        return self.cache_dir / cache_key

    def _get_cached(self, cache_path: Path, max_age_hours: int = 24) -> Optional[Any]:
        """Retrieve cached data if it exists and is fresh"""
        if not cache_path.exists():
            return None

        # Check cache age
        file_age_hours = (time.time() - cache_path.stat().st_mtime) / 3600
        if file_age_hours > max_age_hours:
            return None

        try:
            with cache_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load cache from {cache_path}: {e}")
            return None

    def _save_cache(self, cache_path: Path, data: Any) -> None:
        """Save data to cache"""
        try:
            with cache_path.open("w", encoding="utf-8") as f:
                json.dump(data, f)
        except Exception as e:
            logger.warning(f"Failed to save cache to {cache_path}: {e}")

    def get(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        use_cache: bool = True,
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Make GET request to OpenDota API

        Args:
            endpoint: API endpoint (without base URL)
            params: Query parameters
            use_cache: Whether to use cached results

        Returns:
            JSON response as dictionary
        """
        self._rate_limit()

        if params is None:
            params = {}
        else:
            params = dict(params)
        api_key = self.api_key_provider() if self.api_key_provider else self.api_key
        if api_key:
            params["api_key"] = api_key

        # Check cache first
        if use_cache:
            cache_path = self._get_cache_path(endpoint, params)
            cached_data = self._get_cached(cache_path)
            if cached_data is not None:
                logger.info(f"Cache hit: {endpoint}")
                return cached_data

        url = f"{self.BASE_URL}/{endpoint}"
        logger.info(f"Fetching: {url}")

        try:
            response = self.session.get(url, params=params, timeout=10)
            remaining = response.headers.get("x-rate-limit-remaining-month")
            if remaining is not None:
                try:
                    if int(remaining) < 100:
                        logger.warning(
                            "OpenDota monthly request allowance is low: %s remaining", remaining
                        )
                except ValueError:
                    logger.debug("Unexpected OpenDota rate-limit header: %r", remaining)
            response.raise_for_status()
            data = response.json()

            # Save to cache
            if use_cache:
                self._save_cache(cache_path, data)

            return data
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            raise

    def get_heroes(self) -> List[Dict]:
        """Get all heroes"""
        return self.get("heroes")

    def get_hero_stats(self) -> List[Dict]:
        """Get hero statistics"""
        return self.get("heroStats")

    def get_live_games(self, min_rank: int = 40, ranked_only: bool = True) -> List[Dict]:
        """
        Get live games

        Args:
            min_rank: Minimum skill bracket (60=Immortal, 50=Ancient, 40=Divine, etc)
        """
        params = {"min_rank": min_rank}
        games = self.get("live", params=params, use_cache=False)
        return [game for game in games if is_ranked_match(game)] if ranked_only else games

    def get_matches(
        self,
        limit: int = 100,
        less_than_match_id: int = None,
        use_cache: bool = True,
    ) -> List[Dict]:
        """
        Get recent matches

        Args:
            limit: Number of matches to fetch
            less_than_match_id: Fetch matches with ID less than this
        """
        params = {
            "limit": min(limit, 100),  # API max is 100 per request
        }
        if less_than_match_id:
            params["less_than_match_id"] = less_than_match_id

        # Fetch from public matches endpoint (no skill filter needed)
        # Cursor-based discovery pages are immutable enough to cache and avoid
        # spending quota again after an interrupted collection run.
        return self.get("publicMatches", params=params, use_cache=use_cache)

    def get_match_details(self, match_id: int) -> Dict:
        """Get details for a specific match"""
        return self.get(f"matches/{match_id}")

    def get_player_matches(self, player_id: int, limit: int = 100) -> List[Dict]:
        """Get matches for a specific player"""
        params = {
            "limit": min(limit, 100),
            "skill": 3,  # Only ranked matches
        }
        return self.get(f"players/{player_id}/matches", params=params)

    def get_player_profile(self, account_id: int) -> Dict[str, Any]:
        """Get an OpenDota player profile by the 32-bit Dota account ID."""
        return self.get(f"players/{account_id}")

    def get_player_recent_matches(self, account_id: int) -> List[Dict[str, Any]]:
        """Get a player's recent completed matches."""
        return self.get(f"players/{account_id}/recentMatches", use_cache=False)

    def get_teams(self) -> List[Dict]:
        """Get professional teams"""
        return self.get("teams")

    def get_patches(self) -> List[Dict]:
        """Get OpenDota's ordered patch metadata."""
        return self.get("constants/patch", use_cache=False)


if __name__ == "__main__":
    # Test the API
    api = OpenDotaAPI()

    # Get heroes
    heroes = api.get_heroes()
    print(f"Total heroes: {len(heroes)}")
    print(f"Sample hero: {heroes[0]}")

    # Get live games
    live_games = api.get_live_games(min_rank=60)
    print(f"Live games: {len(live_games)}")
