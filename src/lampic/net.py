"""Plain HTTP downloads that survive cut connections.

Some networks and proxies end long responses early (Python's urllib then reports IncompleteRead,
and a file comes out short). Every download here resumes with a Range request from where it
stopped and keeps going as long as each attempt makes progress. It uses the same HTTP client as
huggingface_hub when that client is available (it already works wherever Hugging Face downloads
work), and falls back to urllib.
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

CHUNK = 1 << 20


class HTTPStatusError(Exception):
    def __init__(self, url: str, code: int):
        super().__init__(f"HTTP {code} for {url}")
        self.code = code


@contextlib.contextmanager
def _open(url: str, headers: dict, timeout: float = 120):
    """Yield (status, headers, iterator of byte chunks)."""
    sess = None
    try:
        from huggingface_hub.utils import get_session

        sess = get_session()
    except Exception:
        sess = None
    if sess is not None and hasattr(sess, "stream"):  # httpx-style client
        with sess.stream("GET", url, headers=headers, follow_redirects=True, timeout=timeout) as r:
            yield r.status_code, r.headers, r.iter_bytes()  # as received: nothing lost on a cut
        return
    if sess is not None and hasattr(sess, "get") and hasattr(sess, "mount"):  # requests.Session
        r = sess.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True)
        try:
            yield r.status_code, r.headers, r.iter_content(chunk_size=None)
        finally:
            r.close()
        return
    req = urllib.request.Request(url, headers=headers)
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        yield e.code, e.headers, iter(())
        return
    with r:
        yield r.status, r.headers, iter(lambda: r.read1(CHUNK), b"")


def download(url: str, dst: str | None = None, expect_size: int | None = None, max_stalls: int = 6) -> bytes | None:
    """GET URL into DST (a file path) or return the bytes when DST is None. A cut connection is
    resumed with a Range request; it gives up only after MAX_STALLS attempts in a row that add
    no bytes. Raises HTTPStatusError for 4xx answers other than 429."""
    buf = None if dst else io.BytesIO()
    part = dst + ".part" if dst else None
    meta_path = part + ".meta" if part else None
    saved_meta: dict = {}
    if meta_path and os.path.isfile(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as _mf:
                saved_meta = json.loads(_mf.read())
        except Exception:
            saved_meta = {}
    stalls, last_err, warned_429 = 0, None, False
    while stalls < max_stalls:
        have = (os.path.getsize(part) if os.path.isfile(part) else 0) if part else buf.tell()
        hdr: dict[str, str] = {}
        if have:
            hdr["Range"] = f"bytes={have}-"
            if saved_meta.get("etag"):
                hdr["If-Range"] = str(saved_meta["etag"])
        before = have
        restarted = False
        try:
            with _open(url, hdr) as (code, h, chunks):
                if code == 416 and have:  # nothing left to send: complete
                    break
                if code == 429:
                    if not warned_429:
                        print(
                            "Hugging Face is rate-limiting this machine: run `hf auth login` for faster downloads",
                            file=sys.stderr,
                            flush=True,
                        )
                        warned_429 = True
                    raise ConnectionError("HTTP 429")
                if code >= 500:
                    raise ConnectionError(f"HTTP {code}")
                if code >= 400:
                    raise HTTPStatusError(url, code)
                etag = h.get("ETag") or h.get("etag")
                total = None
                cr = h.get("Content-Range") or h.get("content-range") or ""
                if code == 206 and "/" in cr and cr.rpartition("/")[2].isdigit():
                    total = int(cr.rpartition("/")[2])
                    # Verify ETag and total size match the .part file version; if not, restart from 0
                    if (
                        (saved_meta.get("etag") and etag and etag != saved_meta["etag"])
                        or (saved_meta.get("total") is not None and total != saved_meta["total"])
                    ):
                        have = 0
                        restarted = True
                        saved_meta = {}
                        if part:
                            open(part, "wb").close()
                        else:
                            buf.seek(0)
                            buf.truncate()
                        raise ConnectionError("remote file changed during resume; restarting")
                elif code == 200:
                    have = 0  # server ignored the range or If-Range failed: start over
                    restarted = True
                    if part:
                        open(part, "wb").close()
                    else:
                        buf.seek(0)
                        buf.truncate()
                    cl = h.get("Content-Length") or h.get("content-length")
                    total = int(cl) if cl and str(cl).isdigit() else None
                if etag or total is not None:
                    if etag:
                        saved_meta["etag"] = etag
                    if total is not None:
                        saved_meta["total"] = total
                    if meta_path:
                        with open(meta_path, "w", encoding="utf-8") as mf:
                            json.dump(saved_meta, mf)
                with (open(part, "ab") if part else contextlib.nullcontext(buf)) as out:
                    for b in chunks:
                        out.write(b)
                        have += len(b)
            if total is None or have >= total:
                break
            raise http.client.IncompleteRead(b"", total - have)
        except HTTPStatusError:
            raise
        except Exception as e:  # cut connection, timeout, reset, IncompleteRead, 5xx/429
            last_err = e
        now = (os.path.getsize(part) if os.path.isfile(part) else 0) if part else buf.tell()
        stalls = 0 if (now > before or restarted) else stalls + 1
        time.sleep(min(2 ** stalls, 20) if stalls else 0.2)
    else:
        raise ConnectionError(f"download of {url} kept failing: {last_err}")
    size = (os.path.getsize(part) if part else buf.tell())
    if expect_size is not None and size != expect_size:
        raise ConnectionError(f"download of {url} is {size} bytes, expected {expect_size}")
    if dst:
        os.replace(part, dst)
        if meta_path and os.path.isfile(meta_path):
            os.remove(meta_path)
        return None
    return buf.getvalue()


def fetch_range(url: str, start: int, n: int, tries: int = 7) -> bytes:
    """N bytes of URL from START. Waits and tries again when the server is busy or the line drops."""
    got, last = b"", None
    for k in range(tries):
        try:
            with _open(url, {"Range": f"bytes={start + len(got)}-{start + n - 1}"}) as (code, _, chunks):
                if code in (429, 500, 502, 503, 504):
                    raise ConnectionError(f"HTTP {code}")
                if code != 206:
                    raise HTTPStatusError(url, code)
                for b in chunks:
                    got += b
            if len(got) >= n:
                return got[:n]
            last = ConnectionError(f"got {len(got)} of {n} bytes")
        except HTTPStatusError:
            raise
        except Exception as e:  # noqa: BLE001  cut connection, timeout, busy server
            last = e
        time.sleep(min(2 ** k, 30))
    raise ConnectionError(f"reading {url} kept failing: {last}")
