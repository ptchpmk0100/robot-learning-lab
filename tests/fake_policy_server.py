"""A stand-in policy server for the pipe tests: speaks the same wire format as tools/lerobot_policy_server.py but holds no
policy. Its action is the state it was sent plus the number of resets it has seen, so a test can tell a reset arrived.
`--die-after N` makes it exit without a reply on the (N+1)th act request; `--bad-reply` answers with an error;
`--noise` prints a line on stdout before its first reply (a library's print), `--garbage` answers with bytes that are not JSON, `--no-action` with ok and no action, `--list-reply` with a JSON list."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rll"))
import policy_wire as wire


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--die-after", type=int, default=-1)
    parser.add_argument("--bad-reply", action="store_true")
    parser.add_argument("--garbage", action="store_true")
    parser.add_argument("--no-action", action="store_true")
    parser.add_argument("--list-reply", action="store_true")
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--cameras", default=None, help="comma-separated cameras a reset reply says are fed")
    args = parser.parse_args()
    resets, acts = 0, 0
    if args.noise:
        print("Loading weights from local directory", flush=True)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    while True:
        payload = wire.read_frame(stdin)
        if payload is None:
            return 0
        header, image = wire.decode_request(payload)
        if header["op"] == "close":
            return 0
        if header["op"] == "reset":
            resets += 1
            fed = {} if args.cameras is None else {"cameras": {f"observation.images.{c}": c for c in args.cameras.split(",")}}
            wire.write_frame(stdout, wire.encode_reply(ok=True, **fed))
            continue
        acts += 1
        if args.die_after >= 0 and acts > args.die_after:
            return 3
        if args.garbage:
            wire.write_frame(stdout, b"not json")
            continue
        if args.no_action:
            wire.write_frame(stdout, wire.encode_reply(ok=True))
            continue
        if args.list_reply:
            wire.write_frame(stdout, b"[1, 2, 3]")
            continue
        if args.bad_reply:
            wire.write_frame(stdout, wire.encode_reply(ok=False, error="the policy refused"))
            continue
        action = [float(x) + resets for x in header["state"]]
        seen = ({"image_sums": {k: int(v.sum()) for k, v in image.items()}, "header_keys": sorted(header)}
                if isinstance(image, dict) else {"image_sum": int(image.sum()) if image is not None else None})
        wire.write_frame(stdout, wire.encode_reply(ok=True, action=action, sentence=header["sentence"], **seen))


if __name__ == "__main__":
    sys.exit(main())
