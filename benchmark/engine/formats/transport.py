"""Anonymous byte range requests over HTTPS, with every answer checked.

No token, no login, no cookie, no private detail in a header. Only the two
model hubs and the storage hosts they forward to are allowed.
"""

from __future__ import annotations

import email.message
import http.client
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

HOSTS = ("huggingface.co", "hf.co", "modelscope.cn", "modelscope.ai", "aliyuncs.com")
AGENT = "weight-format-check/1"
ATTEMPTS = 6
_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


class WrongAnswerError(RuntimeError):
    """The server sent something other than the bytes that were asked for."""


class RefusedAddressError(RuntimeError):
    """The address is not HTTPS or not one of the allowed hosts."""


@dataclass
class Answer:
    """The bytes of one request and what the server said about the whole file."""

    data: bytes
    file_size: int | None = None
    headers: dict[str, str] = field(default_factory=dict)


def check_address(url: str) -> None:
    """Allow HTTPS to the two hubs and their storage, without a name or password."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme != "https" or parts.username or not any(host == h or host.endswith("." + h) for h in HOSTS):
        raise RefusedAddressError(f"{parts.scheme}://{host} is not an allowed address")


class _Forward(urllib.request.HTTPRedirectHandler):
    """Follow redirects to allowed hosts and keep what the hub says on the way."""

    def __init__(self) -> None:
        self.seen: dict[str, str] = {}

    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str,
                         headers: email.message.Message, newurl: str) -> urllib.request.Request | None:
        check_address(newurl)
        self.seen.update({name.lower(): value for name, value in headers.items()})
        return super().redirect_request(req, fp, code, msg, headers, newurl)  # type: ignore[arg-type]


def _body(reply: Any, most: int) -> tuple[bytes, str]:
    """Read up to ``most`` bytes and one more. Returns them, and why it stopped early."""
    data = bytearray()
    try:
        while len(data) <= most:
            piece = reply.read(min(1 << 20, most + 1 - len(data)))
            if not piece:
                break
            data += piece
    except http.client.IncompleteRead as error:
        return bytes(data + error.partial), "the connection ended early"
    except (TimeoutError, ConnectionError, http.client.HTTPException) as error:
        return bytes(data), str(error) or type(error).__name__
    return bytes(data), ""


def _once(url: str, span: tuple[int, int] | None, most: int) -> tuple[Answer, str]:
    """One request. Returns the answer, and a reason when the body came short."""
    check_address(url)
    headers = {"User-Agent": AGENT, "Accept-Encoding": "identity"}
    if span is not None:
        headers["Range"] = f"bytes={span[0]}-{span[1]}"
    forward = _Forward()
    opener = urllib.request.build_opener(forward)
    with opener.open(urllib.request.Request(url, headers=headers), timeout=60) as reply:
        last = {name.lower(): value for name, value in reply.headers.items()}
        answer = Answer(b"", None, {**forward.seen, **last})
        if last.get("content-encoding", "identity") != "identity":
            raise WrongAnswerError(f"the body is encoded as {last['content-encoding']}")
        want = None
        if span is not None:
            found = _RANGE.fullmatch(last.get("content-range", ""))
            if reply.status != 206 or found is None or (int(found[1]), int(found[2])) != span:
                raise WrongAnswerError(
                    f"asked for bytes {span[0]} to {span[1]}, got status {reply.status} "
                    f"and range {last.get('content-range')!r}")
            answer.file_size = int(found[3])
            want = most = span[1] - span[0] + 1
        elif last.get("content-length", "").isdigit():
            want = int(last["content-length"])
        if want is not None and want > most:
            raise WrongAnswerError(f"the file has {want} bytes, more than the {most} allowed here")
        answer.data, reason = _body(reply, most)
    if not reason and (len(answer.data) > most or (want is not None and len(answer.data) != want)):
        reason = f"{len(answer.data)} bytes came, not {want if want is not None else f'at most {most}'}"
    return answer, reason


def get(url: str, span: tuple[int, int] | None, most: int, wasted: Callable[[int], None],
        sleep: Callable[[float], None] = time.sleep) -> Answer:
    """Read ``span`` (both ends included), or a whole small answer up to ``most`` bytes.

    ``wasted`` is told what a failed attempt received, before the next attempt.
    """
    reason, pause = "", 0.0
    for attempt in range(ATTEMPTS):
        if attempt:
            sleep(pause or 2.0 ** attempt)
        pause = 0.0
        try:
            answer, reason = _once(url, span, most)
            if not reason:
                return answer
            wasted(len(answer.data))
        except urllib.error.HTTPError as error:
            if error.code not in (408, 425, 429) and error.code < 500:
                raise
            reason = f"status {error.code}"
            after = (error.headers.get("Retry-After") or "") if error.headers else ""
            pause = min(float(after), 300.0) if after.isdigit() else 0.0
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as error:
            reason = str(error) or type(error).__name__
    raise WrongAnswerError(f"{ATTEMPTS} attempts failed, the last one with: {reason}")
