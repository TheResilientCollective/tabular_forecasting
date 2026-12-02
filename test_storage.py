from __future__ import annotations

import io
import json

import pandas as pd
import pytest
from botocore.exceptions import ClientError

import storage


class FakeClient:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects
        self.puts = []

    def get_object(self, Bucket: str, Key: str):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str):
        self.puts.append((Bucket, Key, Body, ContentType))
        self.objects[Key] = Body


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient({})
    monkeypatch.setattr(storage, "client", lambda: client)
    storage.read_mpox_history.cache_clear()
    yield client
    storage.read_mpox_history.cache_clear()


def test_read_csv_parses_dates(fake):
    fake.objects["a/b.csv"] = b"epiweek_end,cases\n2026-11-21,72\n"
    frame = storage.read_csv("a/b.csv", parse_dates=["epiweek_end"])
    assert frame["epiweek_end"].iloc[0] == pd.Timestamp("2026-11-21")
    assert frame["cases"].iloc[0] == 72


def test_read_csv_missing_key_names_the_notebook(fake):
    with pytest.raises(FileNotFoundError, match="a/missing.csv is missing; run notebooks/x.py"):
        storage.read_csv("a/missing.csv", "notebooks/x.py")


def test_write_csv_without_credentials_fails(fake, monkeypatch):
    monkeypatch.setattr(storage, "has_credentials", lambda: False)
    with pytest.raises(RuntimeError, match="AWS_ACCESS_KEY_ID"):
        storage.write_csv(pd.DataFrame({"a": [1]}), "out/x.csv", index=False)
    assert fake.puts == []


def test_write_csv_round_trip(fake, monkeypatch):
    monkeypatch.setattr(storage, "has_credentials", lambda: True)
    frame = pd.DataFrame({"model": ["naive"], "mae": [1.5]})
    storage.write_csv(frame, "out/x.csv", index=False)
    bucket, key, _, content_type = fake.puts[0]
    assert (bucket, key, content_type) == (storage.BUCKET, "out/x.csv", "text/csv")
    pd.testing.assert_frame_equal(storage.read_csv("out/x.csv"), frame)


def test_read_mpox_history_from_geojson(fake):
    features = [
        {
            "type": "Feature",
            "geometry": None,
            "properties": {
                "Jurisdiction": "California",
                "date_week_start": "2026-11-08",
                "Cases": 3,
                "Week_Type": "Preliminary_1",
            },
        }
    ]
    fake.objects[storage.MPOX_INPUT] = json.dumps({"type": "FeatureCollection", "features": features}).encode()
    frame = storage.read_mpox_history()
    assert list(frame.columns) == ["Jurisdiction", "date_week_start", "Cases", "Week_Type"]
    assert frame["date_week_start"].iloc[0] == pd.Timestamp("2026-11-08")
    assert frame["Cases"].iloc[0] == 3.0
