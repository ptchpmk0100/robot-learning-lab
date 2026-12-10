"""Build the Kaggle input zip for the two missing S1/A4 ACT runs."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

DATASET_ROOTS = ("lift/dataset/", "place/dataset/")
REQUIRED_DATASET_FILES = tuple(f"{task}/dataset/meta/info.json" for task in ("lift", "place"))
TOOL_FILES = ("colab_train.py", "train_summary.py")


class Bad(Exception):
    pass


class FailParser(argparse.ArgumentParser):
    def error(self, message):
        raise Bad(message)


def _safe_dataset_members(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    selected: dict[str, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        if not any(member.name.startswith(root) for root in DATASET_ROOTS):
            continue
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts:
            raise Bad(f"unsafe source bundle path: {member.name}")
        if member.isdir():
            continue
        if not member.isfile():
            raise Bad(f"dataset entry is not a regular file: {member.name}")
        if member.name in selected:
            raise Bad(f"source bundle repeats dataset file: {member.name}")
        selected[member.name] = member
    missing = [name for name in REQUIRED_DATASET_FILES if name not in selected]
    if missing:
        raise Bad(f"source bundle is missing {missing[0]}")
    for name in REQUIRED_DATASET_FILES:
        stream = archive.extractfile(selected[name])
        if stream is None:
            raise Bad(f"source bundle cannot read {name}")
        try:
            value = json.load(stream)
        except (OSError, UnicodeDecodeError, ValueError, RecursionError) as error:
            raise Bad(f"source bundle {name} is not valid JSON ({type(error).__name__})") from None
        episodes = value.get("total_episodes") if isinstance(value, dict) else None
        if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes < 10:
            raise Bad(f"source bundle {name} does not describe at least 10 episodes")
    return selected


def bundle(source_bundle: Path, out_zip: Path, *, root: Path | None = None) -> int:
    source_bundle, out_zip = Path(source_bundle), Path(out_zip)
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    if not source_bundle.is_file():
        raise Bad(f"source bundle {source_bundle} does not exist")
    if out_zip.exists():
        raise Bad(f"{out_zip} already exists; bundles are never overwritten")
    tool_sources = [(root / "tools" / name, f"tools/{name}") for name in TOOL_FILES]
    missing_tool = next((source for source, _ in tool_sources if not source.is_file()), None)
    if missing_tool is not None:
        raise Bad(f"required bundle file is missing: {missing_tool}")

    try:
        with tarfile.open(source_bundle, "r:gz") as source:
            members = _safe_dataset_members(source)
            with zipfile.ZipFile(out_zip, "x", compression=zipfile.ZIP_DEFLATED) as destination:
                for name in sorted(members):
                    stream = source.extractfile(members[name])
                    if stream is None:
                        raise Bad(f"source bundle cannot read {name}")
                    with destination.open(name, "w") as target:
                        shutil.copyfileobj(stream, target)
                for tool_source, target in tool_sources:
                    destination.write(tool_source, target)
    except (tarfile.TarError, zipfile.BadZipFile) as error:
        raise Bad(f"cannot read source bundle ({type(error).__name__})") from None
    print(f"BUNDLE: {out_zip}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = FailParser(prog="kaggle_act_bundle.py")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    try:
        args = parser.parse_args(argv)
        return bundle(Path(args.source), Path(args.out))
    except (Bad, OSError, ValueError) as problem:
        print(f"FAIL: {problem}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
