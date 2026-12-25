"""Check the bilingual guides, their figures and optional release archives."""

from __future__ import annotations

import argparse
import re
import tarfile
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ("README.md", "README.zh-CN.md")
SIZES = {"banner": (960, 280), "concept": (960, 336), "demo": (960, 364), "badges": (None, 22)}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_guide(name: str, language: str, suffix: str) -> None:
    raw = (ROOT / name).read_text(encoding="utf-8")
    body = re.sub(r"^(~~~|```)(?:[^\n]*)\n.*?^\1[ ]*$", "", raw, flags=re.S | re.M)
    anchors = {
        re.sub(r"[^\w\s-]", "", h.strip().lower()).replace(" ", "-")
        for h in re.findall(r"^#{1,6}\s+(.+)$", body, flags=re.M)
    }
    anchors.update(re.findall(r'<a\s+id="([^"]+)"', body))
    links = re.findall(r'\]\(([^ )]+)\)|(?:href|src)="([^"]+)"', body)
    for markdown, html in links:
        ref = urlsplit(markdown or html)
        if ref.scheme or ref.netloc:
            continue
        if ref.path:
            target = ROOT / unquote(ref.path)
            require(target.exists(), f"{name} missing {target}")
        elif ref.fragment:
            require(unquote(ref.fragment) in anchors, f"{name} broken anchor #{ref.fragment}")
    for stem, (width, height) in SIZES.items():
        path = f"assets/{stem}{suffix}.svg"
        require(path in body, f"{name} must link to {path}")
        tree = ElementTree.parse(ROOT / path)
        svg = tree.getroot()
        require(svg.get("{http://www.w3.org/XML/1998/namespace}lang") == language, path)
        require(svg.get("height") == str(height), path)
        if width:
            require(svg.get("width") == str(width), path)
        for element in tree.iter():
            for key, value in element.attrib.items():
                if key.endswith("href"):
                    require(value.startswith("#"), f"External reference in {path}")


def check_archives(dist: Path) -> None:
    (source,) = dist.glob("*.tar.gz")
    (wheel,) = dist.glob("*.whl")
    with tarfile.open(source, "r:gz") as archive:
        files = {m.name.partition("/")[2]: m for m in archive if m.isfile()}
        resources = [ROOT / name for name in GUIDES]
        resources.extend(p for p in (ROOT / "assets").rglob("*") if p.is_file())
        for path in resources:
            key = path.relative_to(ROOT).as_posix()
            require(key in files, f"{key} missing from {source.name}")
            handle = archive.extractfile(files[key])
            require(handle is not None and handle.read() == path.read_bytes(), f"Stale {key}")
    with zipfile.ZipFile(wheel) as package:
        require(package.testzip() is None, f"Corrupt wheel {wheel.name}")
        require(
            any(path.endswith(".dist-info/entry_points.txt") for path in package.namelist()),
            "Missing CLI entry points",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", nargs="?", type=Path, help="directory with one sdist and one wheel")
    args = parser.parse_args()
    check_guide(GUIDES[0], "en", "")
    check_guide(GUIDES[1], "zh-CN", ".zh-CN")
    for asset in (ROOT / "assets").rglob("*.svg"):
        ElementTree.parse(asset)
    if args.dist:
        check_archives(args.dist)
    print("Release checks passed.")


if __name__ == "__main__":
    main()
