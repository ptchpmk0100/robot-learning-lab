import io
import json

import numpy as np
import pytest

from rll import policy_wire as wire


def test_write_frame_flushes_the_little_endian_length_and_payload(tmp_path):
    path = tmp_path / "frame"
    payload = b"x" * 258
    with path.open("wb") as stream:
        wire.write_frame(stream, payload)
        assert path.read_bytes() == b"\x02\x01" + bytes(6) + payload


def test_a_partial_length_at_eof_is_reported_as_a_truncated_header():
    with pytest.raises(EOFError, match="stream ended inside a frame length"):
        wire.read_frame(io.BytesIO(bytes(7)))


def test_single_image_encoding_converts_to_contiguous_uint8_in_logical_pixel_order():
    image = np.arange(24, dtype=np.int16).reshape(2, 4, 3)[:, ::-2]
    head, body = wire.encode_request("act", image=image).split(b"\n", 1)

    assert json.loads(head)["image_shape"] == [2, 2, 3]
    assert body == bytes([9, 10, 11, 3, 4, 5, 21, 22, 23, 15, 16, 17])


@pytest.mark.parametrize("names", ["front", [], ["front", 1], ["front", "front"]])
def test_decode_request_rejects_an_invalid_camera_name_list(names):
    payload = json.dumps({"images": names}).encode() + b"\n"
    with pytest.raises(ValueError, match="list of distinct camera names"):
        wire.decode_request(payload)


def test_decode_request_rejects_malformed_json():
    with pytest.raises(json.JSONDecodeError):
        wire.decode_request(b'{"op":\n')


def test_decode_request_rejects_single_image_bytes_that_do_not_fit_the_shape():
    with pytest.raises(ValueError, match="cannot reshape"):
        wire.decode_request(b'{"image_shape":[1,1,3]}\n\x00\x01')


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception,
                   reason="decode_request accepts a header without its newline separator")
def test_decode_request_requires_the_newline_after_the_header():
    with pytest.raises(ValueError):
        wire.decode_request(b'{"op":"close"}')


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception,
                   reason="decode_request discards trailing bytes when no image is declared")
def test_decode_request_refuses_image_bytes_on_a_close_request():
    with pytest.raises(ValueError):
        wire.decode_request(b'{"op":"close"}\n\x01')


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception,
                   reason="decode_request silently prefers named cameras when both image formats are declared")
def test_decode_request_refuses_both_image_formats_in_one_header():
    payload = b'{"images":["front"],"image_shape":[240,320,3]}\n' + bytes(240 * 320 * 3)
    with pytest.raises(ValueError):
        wire.decode_request(payload)


def test_reply_encoding_produces_a_json_object_a_peer_can_read():
    reply = {"ok": False, "error": "cámara unavailable", "action": None}
    assert json.loads(wire.encode_reply(**reply)) == reply
    assert wire.decode_reply(b'{"ok":true,"action":[0.25,-0.5]}') == {"ok": True, "action": [0.25, -0.5]}


def test_decode_reply_raises_on_invalid_json():
    with pytest.raises(json.JSONDecodeError):
        wire.decode_reply(b'{"ok":')


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception,
                   reason="decode_reply returns non-object JSON despite its dictionary contract")
def test_decode_reply_refuses_a_json_array():
    with pytest.raises(ValueError):
        wire.decode_reply(b"[1,2]")
