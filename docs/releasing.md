# Releases

This page tells how to give a version to a release, how to write the title of a pull request, and
how to publish a release. The releases are on the
[Releases page](https://github.com/BioParser/fine-tuning/releases).

## Versions

The version has the form `<major>.<minor>.<patch>`, for example `1.2.0`
([Semantic Versioning](https://semver.org/)). A release candidate adds `rc<N>`, for example
`1.2.0rc1` (the normal form of [PEP 440](https://peps.python.org/pep-0440/)). Use `a<N>` and
`b<N>` for alpha and beta versions. The tag of a release is `v` and the version, for example
`v1.2.0`.

Increase the part of the version that agrees with the largest change after the last release:

| Change after the last release | Part to increase | Example |
|---|---|---|
| A pull request with the `breaking change` label | major | `1.4.2` to `2.0.0` |
| A pull request with the `type: feat` label | minor | `1.4.2` to `1.5.0` |
| Only other changes | patch | `1.4.2` to `1.4.3` |

A breaking change makes old commands, configs, datasets or adapters fail, or makes them give
different results. Examples: a CLI option that has a new name or that is not there anymore, a new
prompt version, or a different output format.

The version is in three files:

- `pyproject.toml` (`version`).
- `src/bioparser_ft/__init__.py` (`__version__`). The user agent of `bioparser-fetch-pdfs` and
  the `bioparser_ft.json` file of each trained adapter contain this version.
- `uv.lock` (the `fine-tuning` package).

`tests/test_version.py` fails if `pyproject.toml` and `__version__` are different. CI runs
`uv sync --locked`, which fails if `uv.lock` has a different version.

## Pull request titles

The title of each pull request follows [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<optional scope>): <description>
```

Examples:

- `feat(extract): Add the vote of the context fields`
- `fix(evaluate): Count the recall of empty blocks`
- `build(deps): Bump the uv-minor-patch group with 2 updates`

The release notes show the title of each merged pull request. They do not show the commit
messages. For this reason, the title is important.

The **PR title** workflow (`.github/workflows/pr-title.yml`) runs when you open a pull request, and
each time that its title, its description or its commits change. If the title does not have the
form above, the check fails. If the title has the form, the workflow sets the `type: <type>` label.
The release notes put the pull request in the section of this label:

| Type | Use it for | Label | Section of the release notes |
|---|---|---|---|
| `feat` | A new feature | `type: feat` | ✨ Features |
| `fix` | A bug fix | `type: fix` | 🐛 Bug fixes |
| `perf` | A change that makes the code faster | `type: perf` | ⚡ Performance |
| `revert` | A revert of an earlier change | `type: revert` | ⏪ Reverts |
| `docs` | Documentation only | `type: docs` | 📝 Documentation |
| `refactor` | A change of the code that keeps the behavior | `type: refactor` | ♻️ Refactoring |
| `test` | Tests only | `type: test` | 🧪 Tests |
| `build` | The build system or the dependencies | `type: build` | 🏗️ Build and CI |
| `ci` | The CI workflows | `type: ci` | 🏗️ Build and CI |
| `chore` | Other work, for example the version of a release | `type: chore` | 🧹 Maintenance |
| `style` | Formatting only | `type: style` | 🧹 Maintenance |

The **Revert** button of GitHub gives the title `Revert "<title of the reverted pull request>"`.
The workflow accepts this title and sets the `type: revert` label.

These labels also change the release notes:

| Label | Who sets it | Result |
|---|---|---|
| `breaking change` | The PR title workflow, if the title has `!` before the colon (`feat(train)!: Remove --num-gpus`), or if the description has a line that starts with `BREAKING CHANGE: ` | The section 💥 Breaking changes, at the top |
| `dependencies` | Dependabot | The section 📦 Dependencies |
| `skip release notes` | You, or the PR title workflow for the title `chore(release): <version>` | The release notes do not show the pull request |

Do not set or remove the `type: <type>` and `breaking change` labels manually. The workflow
changes them again when the title changes. To move a pull request to a different section, change
its title. A pull request without a type label goes to the section **Other changes**.

A pull request from a fork is different. Its workflow token cannot write labels. For this reason,
the workflow only examines the title, and a maintainer sets the labels that the job log shows.

## Publish a release

1. Find the changes after the last release, and select the version with the table in
   [Versions](#versions). This command shows the release notes before you publish them. Replace
   `v1.2.0` with the new tag, and `v1.1.0` with the last release tag:

   ```bash
   gh api -X POST repos/BioParser/fine-tuning/releases/generate-notes \
       -f tag_name=v1.2.0 -f target_commitish=main -f previous_tag_name=v1.1.0 --jq .body
   ```

2. Set the version in a pull request. Replace `1.2.0` with the new version:

   ```bash
   git switch -c chore/release-1.2.0 origin/main
   uv version 1.2.0 --no-sync  # Changes pyproject.toml and uv.lock. Uses the network.
   # Write the same version in src/bioparser_ft/__init__.py (__version__).
   git commit -am "chore(release): 1.2.0"
   git push -u origin chore/release-1.2.0
   gh pr create --title "chore(release): 1.2.0" --body "Set the version to 1.2.0."
   ```

   The PR title workflow adds the `skip release notes` label to this pull request. Merge the pull
   request when CI passes.

3. Tag the merge commit on `main`, and push the tag:

   ```bash
   git switch main
   git pull --ff-only
   git tag -a v1.2.0 -m "v1.2.0"
   git push origin v1.2.0
   ```

   Push only the release tag. Do not use `git push --tags`: GitHub starts no workflow for a push
   with more than three tags.

   You can put a summary at the top of the release notes. Write the tag name on the first line of
   a file, then an empty line, then the summary in Markdown. Then use the file for the tag message:

   ```bash
   git tag -a v1.2.0 --cleanup=whitespace -F release-summary.md
   ```

   `--cleanup=whitespace` keeps the lines that start with `#` (the Markdown headings). Without this
   option, git removes these lines as comments.

4. The **Release** workflow (`.github/workflows/release.yml`) starts when GitHub receives the tag.
   The workflow runs `.github/scripts/release.sh`, which does these steps:

   1. It stops if the tag does not have the form `v<major>.<minor>.<patch>` (with an optional
      `a<N>`, `b<N>` or `rc<N>`). It also stops if the tagged commit is not on `main`, or if
      `pyproject.toml` or `__version__` has a different version.
   2. It finds the previous release tag. For a final release, it ignores the pre-release tags
      (`a<N>`, `b<N>` and `rc<N>`). As a result, the notes show all the changes after the last
      final release.
   3. It publishes the release with the summary from the tag message and the generated notes. A
      tag with `a<N>`, `b<N>` or `rc<N>` gives a pre-release.

   See the result on the [Actions page](https://github.com/BioParser/fine-tuning/actions/workflows/release.yml)
   and on the [Releases page](https://github.com/BioParser/fine-tuning/releases). You can edit the
   notes on GitHub after the workflow publishes them.

### If the Release workflow fails

The workflow publishes nothing if a check fails. Correct the cause, then remove the tag:

```bash
git push origin :refs/tags/v1.2.0  # Removes the tag on GitHub
git tag -d v1.2.0                  # Removes the local tag
```

Then do step 3 again. If the release exists already, the workflow does nothing. To publish the
release again, delete it on GitHub first.

## Labels

The labels are in the repository already. These commands make them again, for example in a fork:

```bash
gh label create "type: feat" --color 0e8a16 --description "Title type feat: a new feature"
gh label create "type: fix" --color d73a4a --description "Title type fix: a bug fix"
gh label create "type: perf" --color fbca04 --description "Title type perf: a change that makes the code faster"
gh label create "type: revert" --color e99695 --description "Title type revert: a revert of an earlier change"
gh label create "type: docs" --color 0075ca --description "Title type docs: documentation only"
gh label create "type: refactor" --color c5def5 --description "Title type refactor: a change of the code that keeps the behavior"
gh label create "type: test" --color bfd4f2 --description "Title type test: tests only"
gh label create "type: build" --color 5319e7 --description "Title type build: the build system or the dependencies"
gh label create "type: ci" --color d4c5f9 --description "Title type ci: the CI workflows"
gh label create "type: chore" --color ededed --description "Title type chore: other work"
gh label create "type: style" --color f9d0c4 --description "Title type style: formatting only"
gh label create "breaking change" --color b60205 --description "The title has ! before the colon, or the description has BREAKING CHANGE:"
gh label create "skip release notes" --color cfd3d7 --description "The release notes do not show this pull request"
```
