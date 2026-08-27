import json

from src.models.train_sample import raw_record_index, sample_raw_matches, select_records


def write_partition(root, rows):
    partition = root / "patch_1_test"
    partition.mkdir(parents=True)
    source = partition / "matches_00001.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_random_sample_is_bounded_and_reproducible(tmp_path):
    rows = [{"match_id": value, "lobby_type": 7, "padding": "x" * 30} for value in range(20)]
    write_partition(tmp_path, rows)
    index = raw_record_index(tmp_path)
    target = sum(record[2] for record in index[:5])

    first, first_bytes = select_records(index, target, seed=7)
    second, second_bytes = select_records(index, target, seed=7)

    assert first == second
    assert first_bytes == second_bytes
    assert first_bytes <= target


def test_sample_reads_only_ranked_rows(tmp_path):
    rows = [{"match_id": value, "lobby_type": 7 if value != 3 else 0} for value in range(10)]
    write_partition(tmp_path, rows)

    frame, metadata = sample_raw_matches(tmp_path, target_bytes=10_000, seed=42)

    assert 3 not in frame["match_id"].tolist()
    assert frame["lobby_type"].eq(7).all()
    assert metadata["selected_matches"] == 9
