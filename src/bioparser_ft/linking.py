"""Pair the client ETS TSV files with the parsed PDF files (stdlib only).

The pairs come from the normalized file names. For example, ``ETS_Abdel-Hamid and Alqahtani,
2022.tsv`` pairs with ``Abdel-Hamid and Alqahtani, 2022.zip`` (MinerU ``--format zip``) or ``.md``
(``--format markdown``). Write the other pairs in a manifest. The manifest is tab-separated
(``<TAB>`` is a tab character), because the names contain commas:

    tsv<TAB>markdown
    ETS_Abraham et al., 2022 part 2.tsv<TAB>Abraham et al., 2022.zip

More TSV files of one parsed PDF are one article. The parsed files are untrusted input: the code
reads a zip member into memory with a size limit, and never extracts it to the disk (no zip slip).
"""

from __future__ import annotations

import csv
import difflib
import re
import unicodedata
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

MAX_MARKDOWN_BYTES = 32 * 1024 * 1024
MARKDOWN_SUFFIXES = frozenset({".md", ".markdown", ".txt"})
MINERU_ZIP_MEMBER = "markdown.md"  # verified for mineru-kit 4.1.6 and 4.2.3 --format zip
# A damaged zip file gives one of these errors: a bad CRC, damaged compressed data, a missing
# member, an encrypted member or an unknown compression method.
ZIP_ERRORS = (zipfile.BadZipFile, zlib.error, EOFError, KeyError, RuntimeError, NotImplementedError)

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"'}


def paper_key(stem: str) -> str:
    """Normalise a file stem for matching: NFC, ASCII dashes/quotes, no ETS_ prefix,
    collapsed whitespace, casefolded. ("López‐Aguirre" uses U+2010, not "-".)"""
    s = unicodedata.normalize("NFC", stem).translate(_DASHES).translate(_QUOTES)
    if s[:4].casefold() == "ets_":
        s = s[4:]
    return " ".join(s.split()).casefold()


@dataclass(frozen=True)
class MarkdownSource:
    path: Path
    member: str | None = None  # zip member name, None for plain files

    @property
    def key(self) -> str:
        stem = self.path.parent.name if self.path.name == MINERU_ZIP_MEMBER else self.path.stem
        return paper_key(stem)

    def read_text(self, max_bytes: int = MAX_MARKDOWN_BYTES) -> str:
        """Return the text. Raises OSError or ValueError if the file is too large or damaged."""
        if self.member is None:
            with self.path.open("rb") as fh:
                data = fh.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError(f"{self.path.name}: larger than {max_bytes} bytes")
        else:
            try:
                data = read_zip_member(self.path, self.member, max_bytes)
            except ZIP_ERRORS as exc:
                raise ValueError(f"{self.path.name}:{self.member}: damaged zip file ({exc})") from exc
        return data.decode("utf-8", errors="replace")


def read_zip_member(path: Path, member: str, max_bytes: int) -> bytes:
    """The bytes of one member of a zip file, at most max_bytes. The size in the zip directory can be
    wrong, so the function reads one byte more and checks. Raises ValueError for a larger member; the
    errors of ZIP_ERRORS go to the caller."""
    with zipfile.ZipFile(path) as zf, zf.open(member) as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"{path.name}:{member}: larger than {max_bytes} bytes")
    return data


def _zip_markdown_member(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
    except zipfile.BadZipFile:
        return None
    if MINERU_ZIP_MEMBER in names:
        return MINERU_ZIP_MEMBER
    md = sorted(n for n in names if n.lower().endswith(".md") and "/" not in n)
    return md[0] if len(md) == 1 else None


def discover_markdown(root: Path) -> tuple[dict[str, MarkdownSource], list[str]]:
    """All parsed documents under root: *.md/*.markdown/*.txt files and MinerU zips."""
    sources: dict[str, MarkdownSource] = {}
    warnings: list[str] = []
    resolved_root = root.resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if not path.resolve().is_relative_to(resolved_root):
            warnings.append(f"{path.name}: symlink escapes {root.name}, skipped")
            continue
        suffix = path.suffix.lower()
        if suffix in MARKDOWN_SUFFIXES:
            src = MarkdownSource(path)
        elif suffix == ".zip":
            member = _zip_markdown_member(path)
            if member is None:
                warnings.append(f"{path.name}: zip without a single markdown file, skipped")
                continue
            src = MarkdownSource(path, member)
        else:
            continue
        if src.key in sources:
            warnings.append(f"{path.name}: same key as {sources[src.key].path.name}, kept the first")
            continue
        sources[src.key] = src
    return sources, warnings


@dataclass
class Pair:
    markdown: MarkdownSource
    tsv_paths: list[Path]


@dataclass
class LinkResult:
    pairs: list[Pair]
    unmatched_tsv: list[Path] = field(default_factory=list)
    unmatched_markdown: list[MarkdownSource] = field(default_factory=list)
    suggestions: dict[str, str] = field(default_factory=dict)  # tsv name -> close markdown name
    warnings: list[str] = field(default_factory=list)


def _author_and_year(key: str) -> tuple[str, str | None]:
    """Return the first word and the year of a paper key: "abi-said et al., 2022" gives ("abi-said", "2022")."""
    year = re.search(r"(?<!\d)(?:1[5-9]|20)\d\d(?!\d)", key)
    return re.split(r"[\s,]+", key, maxsplit=1)[0], year.group(0) if year else None


def read_manifest(path: Path) -> dict[str, str]:
    """The manifest, with the columns tsv and markdown (file names, not paths).

    The manifest is tab-separated, because the file names of the client contain commas
    ("Abdel-Hamid and Alqahtani, 2022.tsv"). A .csv file is comma-separated: then the names must
    be in quotes ("Save as CSV" of Excel does this).
    """
    delimiter = "," if path.suffix.lower() == ".csv" else "\t"
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        if not reader.fieldnames or not {"tsv", "markdown"} <= set(reader.fieldnames):
            raise ValueError(f"{path}: manifest needs the columns 'tsv' and 'markdown'")
        return {row["tsv"].strip(): row["markdown"].strip() for row in reader if row.get("tsv")}


def link(tsv_dir: Path, markdown_dir: Path, manifest: Path | None = None) -> LinkResult:
    sources, warnings = discover_markdown(markdown_dir)
    by_name = {s.path.name: s for s in sources.values()}
    explicit = read_manifest(manifest) if manifest else {}

    grouped: dict[str, Pair] = {}
    unmatched: list[Path] = []
    resolved_tsv_dir = tsv_dir.resolve()
    for tsv in sorted(tsv_dir.glob("*.tsv")):
        if not tsv.resolve().is_relative_to(resolved_tsv_dir):
            warnings.append(f"{tsv.name}: symlink escapes {tsv_dir.name}, skipped")
            continue
        if tsv.name in explicit:
            src = by_name.get(explicit[tsv.name]) or sources.get(paper_key(Path(explicit[tsv.name]).stem))
            if src is None:
                warnings.append(f"manifest: {explicit[tsv.name]!r} for {tsv.name} not found")
        else:
            src = sources.get(paper_key(tsv.stem))
        if src is None:
            unmatched.append(tsv)
            continue
        grouped.setdefault(src.key, Pair(src, [])).tsv_paths.append(tsv)

    for pair in grouped.values():  # "X, 2020" before "X, 2020 part 2"; "_02" before "_10"
        pair.tsv_paths.sort(key=lambda p: (len(p.stem), p.stem))
    unmatched_md = [s for k, s in sources.items() if k not in grouped]
    # Suggest against all parsed files: a "part 2" TSV belongs to an already-matched PDF. Only a
    # file with the same first author and year: "chen et al., 2023" is not "benda et al., 2023".
    suggestions = {}
    for tsv in unmatched:
        key = paper_key(tsv.stem)
        candidates = [k for k in sources if _author_and_year(k) == _author_and_year(key)]
        close = difflib.get_close_matches(key, candidates, n=1, cutoff=0.8)
        if close:
            suggestions[tsv.name] = sources[close[0]].path.name
    return LinkResult(
        pairs=sorted(grouped.values(), key=lambda p: p.markdown.key),
        unmatched_tsv=unmatched,
        unmatched_markdown=unmatched_md,
        suggestions=suggestions,
        warnings=warnings,
    )
