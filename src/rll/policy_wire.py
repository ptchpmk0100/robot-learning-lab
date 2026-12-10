"""The wire format between the harness and a policy server that runs in another environment (S1/A2).

LeRobot needs numpy<2.3 and the main environment has 2.5, so a LeRobot policy runs in `tools/lerobot_check` as a
separate process (`tools/lerobot_policy_server.py`). This file is the one definition of the format and imports only the
standard library and numpy, so the server loads it by path without importing the `rll` package.

A frame is an 8-byte little-endian length and that many bytes. A request is a JSON header, a newline and then the raw image
bytes (uint8, height x width x 3, shape in the header; none for reset and close). A reply is one JSON object."""
from __future__ import annotations

import json
import struct

import numpy as np

_LENGTH = struct.Struct("<Q")
MAX_FRAME = 64 * 1024 * 1024    # a request is a 96x128x3 image and a few numbers (about 37 kB); anything near this is not a frame


def write_frame(stream, payload: bytes) -> None:
    stream.write(_LENGTH.pack(len(payload)) + payload)
    stream.flush()


def read_frame(stream) -> bytes | None:
    """The next frame, or None if the stream ended cleanly between frames; EOFError if it ended inside one; ValueError if the
    length is beyond MAX_FRAME (text on the stream where a frame should be)."""
    head = stream.read(_LENGTH.size)
    if not head:
        return None
    if len(head) < _LENGTH.size:
        raise EOFError("stream ended inside a frame length")
    (size,) = _LENGTH.unpack(head)
    if size > MAX_FRAME:
        raise ValueError(f"a frame of {size} bytes is far beyond the {MAX_FRAME}-byte limit: the stream is not framed "
                         f"(the first bytes were {head!r})")
    payload = stream.read(size)
    if len(payload) < size:
        raise EOFError(f"stream ended inside a frame: wanted {size} bytes, got {len(payload)}")
    return payload


def encode_request(op: str, state=None, sentence: str = "", image=None, episode_seed: int | None = None) -> bytes:
    header = {"op": op, "sentence": sentence, "state": None if state is None else [float(x) for x in state]}
    if episode_seed is not None:
        header["episode_seed"] = int(episode_seed)
    body = b""
    if image is not None:
        image = np.ascontiguousarray(image, dtype=np.uint8)
        header["image_shape"] = list(image.shape)
        body = image.tobytes()
    return json.dumps(header).encode() + b"\n" + body


def decode_request(payload: bytes):
    """(header dict, image array or None)."""
    head, _, body = payload.partition(b"\n")
    header = json.loads(head)
    shape = header.get("image_shape")
    image = None if shape is None else np.frombuffer(body, np.uint8).reshape(shape)
    return header, image


def encode_reply(**fields) -> bytes:
    return json.dumps(fields).encode()


def decode_reply(payload: bytes) -> dict:
    return json.loads(payload)
