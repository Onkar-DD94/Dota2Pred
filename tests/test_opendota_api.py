from src.data.opendota_api import OpenDotaAPI


def test_api_session_sends_content_signal(tmp_path):
    api = OpenDotaAPI(cache_dir=str(tmp_path))

    assert api.session.headers["Content-Signal"] == ("search=yes, ai-train=no, use=reference")
