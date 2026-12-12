"""The two copies of the version are the same (docs/releasing.md).

The Release workflow also compares them with the tag. This test finds a difference before the tag.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import bioparser_ft


def test_package_version_is_the_project_version() -> None:
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert bioparser_ft.__version__ == pyproject["project"]["version"]
