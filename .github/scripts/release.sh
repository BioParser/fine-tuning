#!/usr/bin/env bash
# Publishes the GitHub release of a version tag. The Release workflow (.github/workflows/release.yml)
# runs this script when somebody pushes a tag, for example v1.2.0. See docs/releasing.md.
#
# The script stops with an error, and publishes nothing, if:
# - the tag does not have the form v<major>.<minor>.<patch>, with an optional a<N>, b<N> or rc<N>,
# - the tagged commit is not on the default branch,
# - pyproject.toml or src/bioparser_ft/__init__.py of the tagged commit has a different version.
#
# The GitHub generator writes the release notes with the sections of .github/release.yml. The notes
# start at the previous release tag on the history of the tagged commit. For a final release, they
# start at the previous final release. As a result, they also show the changes of the pre-releases.
# The message of an annotated tag, without its first paragraph, goes at the top of the notes.
#
# Usage: release.sh <tag>
# Environment: GH_TOKEN, GH_REPO (<owner>/<repo>), DEFAULT_BRANCH (default: main)
# Requirements: git with all the tags and origin/<default branch>, gh, jq, python3 3.11 or newer
set -euo pipefail

tag="${1:?Usage: release.sh <tag>}"
repo="${GH_REPO:?Set GH_REPO to <owner>/<repo>}"
default_branch="${DEFAULT_BRANCH:-main}"

fail() {
  echo "::error title=No release::$*"
  exit 1
}

# 1. The form of the tag: v and a version in the normal form of PEP 440, without epoch, post or dev.
tag_pattern='^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)((a|b|rc)(0|[1-9][0-9]*))?$'
if [[ ! "$tag" =~ $tag_pattern ]]; then
  fail "The tag '$tag' does not have the form v<major>.<minor>.<patch>, with an optional a<N>, b<N> or rc<N>. Examples: v1.2.0, v1.2.0rc1."
fi
version="${tag#v}"
prerelease=false
if [[ -n "${BASH_REMATCH[4]}" ]]; then
  prerelease=true
fi

# 2. The tagged commit is on the default branch.
commit="$(git rev-parse --verify --quiet "refs/tags/${tag}^{commit}")" ||
  fail "The tag $tag is not in the local repository. Use actions/checkout with fetch-depth: 0."
git rev-parse --verify --quiet "refs/remotes/origin/${default_branch}" >/dev/null ||
  fail "origin/${default_branch} is not in the local repository. Use actions/checkout with fetch-depth: 0."
git merge-base --is-ancestor "$commit" "refs/remotes/origin/${default_branch}" ||
  fail "The commit $commit of $tag is not on ${default_branch}. Tag a commit of ${default_branch}."

# 3. The version in the files of the tagged commit.
project_version="$(git show "${commit}:pyproject.toml" |
  python3 -c 'import sys, tomllib; print(tomllib.load(sys.stdin.buffer)["project"]["version"])')"
package_version="$(git show "${commit}:src/bioparser_ft/__init__.py" |
  sed -n 's/^__version__ = "\([^"]*\)"$/\1/p')"
if [[ "$project_version" != "$version" ]]; then
  fail "The tag is $tag, but the version in pyproject.toml is $project_version. Merge the version pull request, then tag its merge commit."
fi
if [[ "$package_version" != "$version" ]]; then
  fail "The tag is $tag, but __version__ in src/bioparser_ft/__init__.py is ${package_version:-(not found)}."
fi

# 4. The previous release tag. The first release has none: its notes start at the first commit.
#    A final release after pre-releases, without an earlier final release, also finds no tag. Then
#    GitHub selects the start of the notes. v1.0.0, the first release of this repository, has no
#    pre-releases.
describe=(git describe --tags --abbrev=0 --match 'v[0-9]*')
if [[ "$prerelease" == false ]]; then
  describe+=(--exclude '*a[0-9]*' --exclude '*b[0-9]*' --exclude '*rc[0-9]*')
fi
previous="$("${describe[@]}" "${commit}^" 2>/dev/null || true)"

# 5. The summary: the message of an annotated tag without its signature and its first paragraph.
#    The GitHub API gives the tag object also if the checkout changed the tag into a lightweight tag.
#    The message of the API contains the signature of a signed tag. Remove the signature first: a
#    signed tag with only a first line has no empty line before its signature.
summary=""
tag_ref="$(gh api "repos/${repo}/git/ref/tags/${tag}")"
if [[ "$(jq -r '.object.type' <<<"$tag_ref")" == "tag" ]]; then
  message="$(gh api "repos/${repo}/git/tags/$(jq -r '.object.sha' <<<"$tag_ref")" --jq '.message')"
  summary="$(sed -E '/^-----BEGIN (PGP SIGNATURE|SSH SIGNATURE|SIGNED MESSAGE)-----$/,$d' <<<"$message" |
    sed '1,/^[[:space:]]*$/d')"
fi

# 6. Publish. A second run for the same tag does nothing. Only "release not found" means that there
#    is no release: stop on all other errors, for example a network error.
if view_error="$(gh release view "$tag" --json tagName 2>&1 >/dev/null)"; then
  echo "::notice title=Release exists::The release $tag exists already. Nothing to do."
  exit 0
elif [[ "$view_error" != *"release not found"* ]]; then
  fail "gh cannot read the release $tag: $view_error"
fi

args=(release create "$tag" --verify-tag --title "$tag" --generate-notes)
if [[ -n "$previous" ]]; then
  args+=(--notes-start-tag "$previous")
fi
if [[ -n "$summary" ]]; then
  # gh puts these notes before the generated notes. The empty line ends the last paragraph.
  args+=(--notes "${summary}"$'\n')
fi
if [[ "$prerelease" == true ]]; then
  args+=(--prerelease)
else
  # Only the highest final version is "Latest", also if a patch release of an older version is newer.
  highest="$(git tag --list 'v[0-9]*' --sort=-v:refname | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sed -n 1p || true)"
  if [[ "$highest" != "$tag" ]]; then
    args+=(--latest=false)
  fi
fi

echo "Tag: $tag. Commit: $commit. Pre-release: $prerelease. Notes start at: ${previous:-the first commit}."
gh "${args[@]}"
