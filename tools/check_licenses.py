"""Verify installed wheel notices against the reviewed source checkout."""

from importlib.metadata import distribution

from export_public import NOTICES, ROOT


def main():
    package = distribution("riichiforge")
    metadata = package.metadata
    if metadata.get_all("License-Expression") != ["MIT"]:
        raise ValueError("expected one SPDX license expression for RiichiForge")
    if set(metadata.get_all("License-File", [])) != NOTICES:
        raise ValueError("wheel License-File entries differ from the release list")
    paths = {p.as_posix(): p for p in package.files or ()}
    for name in sorted(NOTICES):
        key = f"riichiforge-{package.version}.dist-info/licenses/{name}"
        source = (ROOT / name).read_bytes()
        if not source.strip() or key not in paths or paths[key].read_binary() != source:
            raise ValueError(f"missing, empty or changed license file: {name}")
    print(f"RiichiForge {package.version}: MIT and {len(NOTICES)} notice files verified")


if __name__ == "__main__":
    main()
