"""The wire format between the harness and a policy server that runs in another environment (S1/A2).

LeRobot needs numpy<2.3 and the main environment has 2.5, so a LeRobot policy runs in `tools/lerobot_check` as a
separate process (`tools/lerobot_policy_server.py`). This file is the one definition of the format and imports only the
standard library and numpy, so the server loads it by path without importing the `rll` package.

A frame is an 8-byte little-endian length and that many bytes. A request is a JSON header, a newline and then the raw image
bytes (uint8, height x width x 3, shape in the header; none for reset and close). A request with named cameras (the sorting
task) has `images`, a list of names, in the header and one 240x320x3 image per name, in that order. A reply is one JSON
object."""
from __future__ import annotations

import json
import struct

import numpy as np

_LENGTH = struct.Struct("<Q")
MAX_FRAME = 64 * 1024 * 1024    # a request is a few images and numbers (under 1 MB); anything near this is not a frame
CAMERA_SHAPE = (240, 320, 3)    # of each named camera image


class WireFormatError(ValueError):
    """A wire-format violation that can be reported to the peer."""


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


def encode_request(op: str, state=None, sentence: str = "", image=None, episode_seed: int | None = None,
                   images: dict | None = None) -> bytes:
    header = {"op": op, "sentence": sentence, "state": None if state is None else [float(x) for x in state]}
    if episode_seed is not None:
        header["episode_seed"] = int(episode_seed)
    body = b""
    if images is not None:
        if image is not None:
            raise ValueError("a request carries one image or named images, not both")
        if not images:
            raise ValueError("a request with named images has no camera in it")
        for name, value in images.items():      # never converted: a float image cast to uint8 would be silently black
            value = np.asarray(value)
            if value.dtype != np.uint8 or value.shape != CAMERA_SHAPE:
                raise ValueError(f"camera {name!r} must be a uint8 image of shape {CAMERA_SHAPE}, got {value.dtype} "
                                 f"{value.shape}")
            body += value.tobytes()
        header["images"] = list(images)
    if image is not None:
        image = np.ascontiguousarray(image, dtype=np.uint8)
        header["image_shape"] = list(image.shape)
        body = image.tobytes()
    return json.dumps(header).encode() + b"\n" + body


def decode_request(payload: bytes):
    """(header dict, image): an array, a dict of name -> array for named cameras, or None."""
    head, separator, body = payload.partition(b"\n")
    header = json.loads(head)
    names = header.get("images")
    if not separator:
        raise WireFormatError("request header is missing the newline separator")
    if "images" in header and "image_shape" in header:
        raise WireFormatError("request header declares both images and image_shape")
    if names is not None:
        size = int(np.prod(CAMERA_SHAPE))
        if (not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names)
                or len(set(names)) != len(names)):
            raise ValueError(f"images must be a list of distinct camera names, got {names!r}")
        if len(body) != size * len(names):
            raise ValueError(f"{len(names)} cameras need {size * len(names)} bytes, the request has {len(body)}")
        return header, {name: np.frombuffer(body, np.uint8, size, i * size).reshape(CAMERA_SHAPE)
                        for i, name in enumerate(names)}
    shape = header.get("image_shape")
    if shape is None:
        if body:
            raise WireFormatError("request has trailing bytes without an image declaration")
        return header, None
    return header, np.frombuffer(body, np.uint8).reshape(shape)


def encode_reply(**fields) -> bytes:
    return json.dumps(fields).encode()


def decode_reply(payload: bytes) -> dict:
    reply = json.loads(payload)
    if not isinstance(reply, dict):
        raise WireFormatError("reply is not a JSON object")
    return reply
