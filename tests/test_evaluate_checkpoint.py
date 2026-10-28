from __future__ import annotations

import json

import pytest

from dopd.evaluate_checkpoint import _load_partial_records, _validate_partial_records


def _record(row_id: str, correct: bool = False) -> dict:
    return {"id": row_id, "correct": correct}


def test_load_partial_records_preserves_valid_prefix(tmp_path):
    output = tmp_path / "gsm8k.jsonl"
    records = [_record("gsm8k/test/0", True), _record("gsm8k/test/1")]
    output.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )

    assert _load_partial_records(output) == records


def test_load_partial_records_discards_truncated_final_line(tmp_path):
    output = tmp_path / "gsm8k.jsonl"
    record = _record("gsm8k/test/0", True)
    output.write_text(json.dumps(record) + "\n{\"id\":", encoding="utf-8")

    assert _load_partial_records(output) == [record]
    assert output.read_text(encoding="utf-8") == json.dumps(record) + "\n"


def test_validate_partial_records_requires_dataset_prefix():
    dataset = [{"id": "gsm8k/test/0"}, {"id": "gsm8k/test/1"}]
    _validate_partial_records([_record("gsm8k/test/0")], dataset, "gsm8k")

    with pytest.raises(RuntimeError, match="not a prefix"):
        _validate_partial_records([_record("gsm8k/test/1")], dataset, "gsm8k")
