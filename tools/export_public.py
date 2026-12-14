"""Check a reviewed list of public files and optionally write a reproducible ZIP."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import re
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "release/public-files.txt"
PREFIX = "RiichiForge/"
NOTICES = {"LICENSE", "NOTICE", "THIRD_PARTY.md", "docs/data-usage.md"}
SUFFIXES = {
    ".py",
    ".cpp",
    ".cff",
    ".hpp",
    ".cu",
    ".cuh",
    ".sh",
    ".md",
    ".json",
    ".sha256",
    ".svg",
    ".tex",
    ".yml",
    ".toml",
    ".txt",
}
# Keep only the two reviewed, typeset benchmark reports.
REPORTS = {
    "docs/figures/riichiforge-benchmarks.pdf",
    "docs/figures/riichiforge-v0.6.0.pdf",
}
LOCAL = re.compile(
    r"/(?:Users|home)/[\w.-]+/|[A-Z]:\\Users\\|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
LINK = re.compile(r"\]\(([^)\s]+)\)")


def read_files(root):
    names = (root / MANIFEST).read_text(encoding="utf-8").splitlines()
    if not names or names != sorted(set(names)) or MANIFEST not in names:
        raise ValueError("manifest must be sorted, duplicate-free and include itself")
    missing = NOTICES.difference(names)
    if missing:
        raise ValueError(f"missing license or notices in manifest: {sorted(missing)}")
    files = {}
    for name in names:
        rel = PurePosixPath(name)
        if (
            not name
            or rel.is_absolute()
            or str(rel) != name
            or ".." in rel.parts
            or "\\" in name
            or ":" in name
            or ".git" in rel.parts
        ):
            raise ValueError(f"unsafe entry {name!r}")
        path = root / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"missing file or symlink in {name}")
        if rel.suffix not in SUFFIXES and name not in {
            ".gitattributes",
            ".gitignore",
            "LICENSE",
            "NOTICE",
            *REPORTS,
        }:
            raise ValueError(f"unexpected file type in {name}")
        data = path.read_bytes()
        if len(data) > 1_000_000:
            raise ValueError(f"review file size in {name}")
        if name in REPORTS:
            if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF"):
                raise ValueError("invalid benchmark report")
            text = data.decode("latin-1")
        else:
            text = data.decode("utf-8")
        if (name not in REPORTS and b"\x00" in data) or LOCAL.search(text):
            raise ValueError(
                f"inspect file size, content or machine-specific paths in {name}"
            )
        files[name] = data

    for name, data in files.items():
        if not name.endswith(".md"):
            continue
        for target in LINK.findall(data.decode("utf-8")):
            url = urlsplit(target)
            if url.scheme in ("https", "http", "mailto") or target.startswith("#"):
                continue
            dest = (root / name).parent / unquote(url.path)
            ref = dest.resolve().relative_to(root).as_posix()
            if (
                url.scheme
                or url.netloc
                or (
                    ref not in files
                    and not any(key.startswith(ref + "/") for key in files)
                )
            ):
                raise ValueError(f"{name} links outside the public tree: {target}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip", type=Path, help="create a new archive, never overwrite one"
    )
    args = parser.parse_args()
    files = read_files(ROOT)
    print(f"{len(files)} files, {sum(map(len, files.values())):,} bytes")
    if args.zip:
        args.zip.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(args.zip, "x") as out:
            for name, data in files.items():
                info = ZipInfo(PREFIX + name)
                info.create_system = 3
                info.external_attr = (
                    0o100755 if name.endswith(".sh") else 0o100644
                ) << 16
                out.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        print(hashlib.sha256(args.zip.read_bytes()).hexdigest(), args.zip)


if __name__ == "__main__":
    main()
