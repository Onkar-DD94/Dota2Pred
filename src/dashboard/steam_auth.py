"""Steam OpenID 2.0 authentication helpers for the Streamlit dashboard."""

import os
import re
from typing import Any, Mapping, Optional
from urllib.parse import urlencode, urlsplit, urlunsplit

import requests

STEAM_OPENID_ENDPOINT = "https://steamcommunity.com/openid/login"
STEAM_OPENID_NAMESPACE = "http://specs.openid.net/auth/2.0"
CLAIMED_ID_PATTERN = re.compile(r"^https://steamcommunity\.com/openid/id/(\d{17})$")


def clean_public_url(url: str) -> str:
    """Remove callback query/fragment data while preserving the public app URL."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", "", ""))


def public_dashboard_url(current_url: str) -> str:
    """Use the configured public callback URL or the current browser URL."""
    return clean_public_url(os.getenv("DASHBOARD_PUBLIC_URL") or current_url)


def build_steam_login_url(return_to: str) -> str:
    return_to = clean_public_url(return_to)
    parts = urlsplit(return_to)
    realm = urlunsplit((parts.scheme, parts.netloc, "/", "", ""))
    query = urlencode(
        {
            "openid.ns": STEAM_OPENID_NAMESPACE,
            "openid.mode": "checkid_setup",
            "openid.return_to": return_to,
            "openid.realm": realm,
            "openid.identity": "http://specs.openid.net/auth/2.0/identifier_select",
            "openid.claimed_id": "http://specs.openid.net/auth/2.0/identifier_select",
        }
    )
    return f"{STEAM_OPENID_ENDPOINT}?{query}"


def _single_values(params: Mapping[str, Any]) -> dict[str, str]:
    result = {}
    for key, value in params.items():
        if isinstance(value, (list, tuple)):
            value = value[-1] if value else ""
        result[str(key)] = str(value)
    return result


def verify_steam_openid(
    params: Mapping[str, Any],
    expected_return_to: str,
    session: Optional[requests.Session] = None,
) -> int:
    """Verify Steam's signed callback and return the authenticated SteamID64."""
    values = _single_values(params)
    if values.get("openid.ns") != STEAM_OPENID_NAMESPACE:
        raise ValueError("Unexpected OpenID namespace")
    if values.get("openid.mode") != "id_res":
        raise ValueError("Steam authentication was cancelled or incomplete")
    if values.get("openid.op_endpoint") != STEAM_OPENID_ENDPOINT:
        raise ValueError("Unexpected OpenID provider")
    if clean_public_url(values.get("openid.return_to", "")) != clean_public_url(expected_return_to):
        raise ValueError("OpenID return URL does not match this dashboard")
    claimed = values.get("openid.claimed_id", "")
    match = CLAIMED_ID_PATTERN.fullmatch(claimed)
    if not match or values.get("openid.identity") != claimed:
        raise ValueError("Steam returned an invalid claimed identity")

    verification = {key: value for key, value in values.items() if key.startswith("openid.")}
    verification["openid.mode"] = "check_authentication"
    client = session or requests.Session()
    response = client.post(STEAM_OPENID_ENDPOINT, data=verification, timeout=15)
    response.raise_for_status()
    lines = dict(line.split(":", 1) for line in response.text.splitlines() if ":" in line)
    if lines.get("is_valid") != "true":
        raise ValueError("Steam could not verify this login response")
    return int(match.group(1))
