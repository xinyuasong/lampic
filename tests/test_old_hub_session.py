"""huggingface_hub before 1.0 hands out a requests session. Its `stream` is a setting, not a function."""

import pytest

from lampic import net


class Answer:
    status_code = 200
    headers = {"Content-Length": "6"}

    def iter_content(self, chunk_size=None):
        yield b"abc"
        yield b"def"

    def close(self):
        self.closed = True


class RequestsSession:
    stream = False

    def mount(self, prefix, adapter):
        """Only there to look like the real one."""

    def get(self, url, stream=False, **kwargs):
        assert stream, "the whole file would be read into memory"
        return Answer()


def test_a_file_is_read_through_a_requests_session(monkeypatch):
    hub_utils = pytest.importorskip("huggingface_hub.utils")
    monkeypatch.setattr(hub_utils, "get_session", RequestsSession)
    with net._open("https://example.invalid/x.tar", {}) as (code, _, chunks):
        assert (code, b"".join(chunks)) == (200, b"abcdef")
