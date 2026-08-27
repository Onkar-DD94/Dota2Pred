import json

from src.models.train import load_latest_raw_partition, load_training_data


def test_latest_raw_partition_loads_only_ranked_matches(tmp_path):
    older = tmp_path / "patch_1_old"
    newer = tmp_path / "patch_2_new"
    older.mkdir()
    newer.mkdir()
    (older / "manifest.json").write_text("{}", encoding="utf-8")
    (newer / "manifest.json").write_text("{}", encoding="utf-8")
    (newer / "matches_00001.jsonl").write_text(
        "\n".join(
            json.dumps({"match_id": match_id, "lobby_type": lobby_type})
            for match_id, lobby_type in ((10, 7), (11, 0), (12, 7))
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = load_latest_raw_partition(tmp_path)

    assert loaded["match_id"].tolist() == [10, 12]
    assert loaded["lobby_type"].eq(7).all()


def test_training_loader_returns_empty_without_local_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    loaded = load_training_data({"data_dir": str(tmp_path / "processed")})

    assert loaded.empty
