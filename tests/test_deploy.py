"""The container's start script, with AWS faked."""

import re
from pathlib import Path

import pytest

from deploy import start

ROOT = Path(__file__).parent.parent


class ClientError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class ParameterNotFound(Exception):
    pass


class FakeS3:
    exceptions = type("Exceptions", (), {"ClientError": ClientError})

    def __init__(self, *names, code="404"):
        self.names, self.code = names, code

    def download_file(self, bucket, name, path):
        if name not in self.names:
            raise ClientError(self.code)
        Path(path).write_text(f"{bucket}/{name}")


class FakeSSM:
    exceptions = type("Exceptions", (), {"ParameterNotFound": ParameterNotFound})

    def __init__(self, value=None):
        self.value = value

    def get_parameter(self, Name, WithDecryption):
        if self.value is None:
            raise ParameterNotFound
        assert WithDecryption
        return {"Parameter": {"Value": self.value}}


def test_all_files_are_downloaded(tmp_path):
    names = start.REQUIRED + start.OPTIONAL
    start.fetch_data(FakeS3(*names), "bucket", tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == set(names)


def test_past_forecasts_may_be_missing(tmp_path, capsys):
    start.fetch_data(FakeS3(*start.REQUIRED), "bucket", tmp_path)
    assert "past forecasts are left out" in capsys.readouterr().out


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(SystemExit, match="forecasts.parquet is not in the bucket"):
        start.fetch_data(FakeS3("clean.parquet"), "bucket", tmp_path)


def test_other_errors_are_not_taken_for_a_missing_file(tmp_path):
    with pytest.raises(ClientError, match="403"):
        start.fetch_data(FakeS3(code="403"), "bucket", tmp_path)


def test_key_is_optional_and_never_printed(capsys):
    assert start.fetch_key(FakeSSM(), "name") is None
    assert start.fetch_key(FakeSSM("sk-ant-secret"), "name") == "sk-ant-secret"
    assert "secret" not in capsys.readouterr().out


def test_the_app_ends_itself():
    assert start.command("3")[:2] == ["timeout", "3h"]
    with pytest.raises(ValueError):
        start.command("soon")


def test_the_image_gets_no_data_or_keys():
    allowed = re.findall(r"^!(.+)$", (ROOT / ".dockerignore").read_text(), re.MULTILINE)
    assert (ROOT / ".dockerignore").read_text().splitlines()[1] == "*"
    assert not [path for path in allowed if "data/" in path or "secrets" in path]
