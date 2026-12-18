#!/usr/bin/env python3
"""Update the project version everywhere.

Usage:
    pixi run update-version              # next patch after the latest tag
    pixi run update-version 1.2.3      # explicit version
    pixi run update-version --changelog  # also update CHANGELOG.md
    pixi run update-version --commit     # also commit the changes
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import warnings
import tempfile
import contextlib
from pathlib import Path

# Control variables for the package
CMAKE_VERSION_VARIABLE = "DEFAULT_YGGDRASIL_RAPIDJSON_VERSION"
EXAMPLE_VERSION = "1.2.3"
EXCLUDE_FROM_DIFF = [
    "thirdparty/gtest",
]

# Regexes capture the version assignment so surrounding formatting is kept.
PATTERNS = {
    "pixi.toml": (
        r'(?m)^(version\s*=\s*)"([^"]+)"',
        r'\g<1>"{version}"'
    ),
    "pyproject.toml": (
      r'(?m)^(version\s*=\s*)"([^"]+)"',
      r'\g<1>"{version}"'
    ),
    "CMakeLists.txt": (
        r'(?m)(\s*' + CMAKE_VERSION_VARIABLE + r'\s*)"([^"]+)"',
        r'\g<1>"{version}"'
    ),
    "conda.recipe/recipe.yaml": (
        r'(?m)^(\s*version\s*:\s*)"([^"]+)"',
        r'\g<1>"{version}"',
    ),
    "docs/conf.py": (
        r'(?m)^(\s*release\s*=\s*)"([^"]+)"',
        r'\g<1>"{version}"',
    ),
}
OPTIONAL_PATTERNS = [
    "pyproject.toml",
    "CMakeLists.txt",
    "docs/conf.py",
]
ALTERNATE_LOCATIONS = {
    "conda.recipe/recipe.yaml": "recipe/recipe.yaml",
    "CHANGELOG.md": "CHANGES.rst",
    "docs/conf.py": "docs/source/conf.py",
}
PART_NAMES = ["major", "minor", "patch", "exten"]

NPARTS_VERSION = len(EXAMPLE_VERSION.split("."))
SEMVER = re.compile(
    r"\.".join(NPARTS_VERSION * [r"\d+"])
    + r"(?:[-+][0-9A-Za-z.+-]+)?\Z"
)
BASE_VERSION = re.compile(
    r"v?" + r"\.".join(NPARTS_VERSION * [r"(\d+)"])
    + r"(?:[-+][0-9A-Za-z.+-]+)?\Z"
)
CHANGELOG_BASE = None
CHANGELOG_NAMES = [
    "CHANGELOG.md",
    "CHANGELOG.rst",
    "CHANGES.md",
    "CHANGES.rst",
]
for CHANGELOG_BASE in CHANGELOG_NAMES:
    if (Path(__file__).resolve().parents[1] / CHANGELOG_BASE).exists():
        break
if CHANGELOG_BASE.endswith(".md"):
    CHANGELOG_VERSION_PREFIX = r"^(?P<indent> *)\#+\s+\[?v?"
else:
    CHANGELOG_VERSION_PREFIX = r"^(?P<indent> *)\[?v?"
CHANGELOG_VERSION_HEADING = re.compile(
    CHANGELOG_VERSION_PREFIX
    + r"(?P<version>" + r"\.".join(NPARTS_VERSION * [r"\d+"]) + ")"
    + r"(?:[-+][0-9A-Za-z.+-]+)?",
    # + r"(?:\s+(?P<date>\(\d+\-\d+\-\d+\)))?\s*$",
    re.MULTILINE
)
PIXI_VERSION = re.compile(r'(?m)^version\s*=\s*"([^"]+)"')


def parse_base(value: str) -> tuple | None:
    """Return (major, minor, patch, exten), ignoring an optional
    v prefix/suffix."""
    match = BASE_VERSION.fullmatch(value.strip())
    if match is None:
        return None
    return tuple(int(part) for part in match.groups())


def next_version(base: tuple, part: str | None = None) -> str:
    base_next = list(base)
    if part is None:
        part = PART_NAMES[len(base) - 1]
    if part == "none":
        pass
    elif part in PART_NAMES:
        idx = PART_NAMES.index(part)
        base_next[idx] += 1
        for i in range(idx + 1, len(base_next)):
            base_next[i] = 0
    else:
        raise ValueError(part)
    return ".".join(str(x) for x in base_next)


def run_and_check(cmd: list, dry_run: bool = False,
                  ask_user: bool | str = False,
                  root: str | None = None,
                  quiet: bool = False,
                  debug: bool = False,
                  **kwargs) -> bool | str:
    r"""Run a subprocess with checks and logging."""
    kwargs.setdefault("check", False)
    if kwargs.get("capture_output", False):
        kwargs.setdefault("text", True)
    if root:
        kwargs.setdefault("cwd", root)
    if ask_user:
        if ask_user is True:
            ask_user = f"RUN {' '.join(cmd)}?"
        try:
            response = input(f"{ask_user} [y/N] ")
        except (EOFError, KeyboardInterrupt):
            response = ""
        if response.strip().lower() not in ("y", "yes"):
            print("update-version: aborted by user")
            return False
    if dry_run:
        print("DRY-RUN: " + ' '.join(cmd))
        if kwargs.get("capture_output", False):
            return "fake output"
        return True
    try:
        result = subprocess.run(cmd, **kwargs)
    except OSError as exc:
        if not quiet:
            print(f"update-version: error: cannot run {cmd[0]}: {exc}",
                  file=sys.stderr)
        return False
    if debug:
        import pdb
        pdb.set_trace()
    if result.returncode != 0:
        if not quiet:
            print(
                f"update-version: error: \"{' '.join(cmd)}\" "
                f"failed with exit code {result.returncode}",
                file=sys.stderr,
            )
        return False
    if kwargs.get("capture_output", False):
        return result.stdout
    return True


def git_tags(root: Path, method: str = "all") -> list | str:
    r"""Get git tags."""
    if method == "nearest":
        out = run_and_check(
            ["git", "describe", "--tags", "--abbrev=0"],
            cwd=root,
            capture_output=True,
        )
    elif method == "local":
        out = run_and_check(
            ["git", "tag", "--list", "--sort=-v:refname"],
            cwd=root,
            capture_output=True,
        )
    elif method == "remote":
        out = run_and_check(
            ["git", "ls-remote", "--tags", "--refs",
             "--sort=-v:refname", "origin"],
            cwd=root,
            capture_output=True,
        )
    elif method == "all":
        out = git_tags(root, method="local")
        if not out:
            return out
        out_remote = git_tags(root, method="remote")
        if out_remote:
            out += [x for x in out_remote if x not in out]
        return out
    else:
        raise ValueError(method)
    if out:
        if method == "nearest":
            return out.strip()
        out = out.splitlines()
        if method == "remote":
            out = [x.split("refs/tags/")[-1] for x in out]
        return out
    return None


def version_from_git(root: Path) -> tuple[tuple, str] | None:
    """Use the tag nearest HEAD, falling back to the highest version tag."""
    nearest_tag = git_tags(root, method="nearest")
    tags = git_tags(root)
    nearest_base = (parse_base(nearest_tag) if nearest_tag else None)
    candidates = []
    if tags:
        candidates.extend(tags)
    for tag in candidates:
        base = parse_base(tag)
        if base is not None:
            if nearest_base is not None and nearest_base != base:
                warnings.warn(
                    f"update-version: "
                    f"The nearest tag is \"{nearest_tag}\" "
                    f"but the highest tag is \"{tag}\". "
                    f"make sure you pull changes from the "
                    f"remote for the default branch before "
                    f"creating a PR"
                )
            return base, f"git tag {tag}"
    if nearest_base is not None:
        return nearest_base, f"git tag {nearest_tag}"
    return None


def path_to_file(root: Path, relative: str):
    path = root / relative
    if relative in ALTERNATE_LOCATIONS and not path.is_file():
        alt_path = root / ALTERNATE_LOCATIONS[relative]
        if alt_path.is_file():
            return alt_path
    return path


def version_pattern_for_file(root: Path, relative: str,
                             path: Path | None = None) -> tuple[str, str]:
    if path is None:
        path = path_to_file(root, relative)
    pattern = PATTERNS.get(relative, None)
    if pattern is None:
        print(f"update-version: error: no version "
              f"pattern defined for {relative}",
              file=sys.stderr)
        return False
    if not path.is_file():
        if relative in OPTIONAL_PATTERNS:
            print(f"update-version: missing optional "
                  f"file {relative}")
            return True
        else:
            print(f"update-version: error: missing file "
                  f"{relative}",
                  file=sys.stderr)
            return False
    return pattern


def version_match_from_file(root: Path, relative: str,
                            path: Path | None = None):
    if path is None:
        path = path_to_file(root, relative)
    pattern = version_pattern_for_file(root, relative, path=path)
    if isinstance(pattern, bool):
        return pattern
    regex, replacement = pattern
    match = re.compile(regex).search(path.read_text())
    if match is None:
        if relative in OPTIONAL_PATTERNS:
            print(f"update-version: missing version in "
                  f"optional file {relative}")
            return True
        else:
            print(f"update-version: error: version not found in "
                  f"{relative}", file=sys.stderr)
            return False
    return match


def version_from_file(root: Path, relative: str,
                      path: Path | None = None) -> tuple:
    if path is None:
        path = path_to_file(root, relative)
    match = version_match_from_file(root, relative, path=path)
    if isinstance(match, bool):
        return match
    base = parse_base(match.group(2))
    if base is None:
        print(f"update-version: error: invalid version in "
              f"{relative}: {match.group(2)}")
        return False
    return base


def replace_version_in_file(root: Path, relative: str, version: str,
                            path: Path | None = None) -> bool | str:
    # TODO: Special handling of changelog
    if path is None:
        path = path_to_file(root, relative)
    pattern = version_pattern_for_file(root, relative, path=path)
    if isinstance(pattern, bool):
        return pattern
    regex, replacement = pattern
    text = path.read_text()
    if "{version}" in replacement:
        replacement_ver = replacement.format(version=version)
    else:
        base = parse_base(version)
        replacement_ver = replacement
        for k, v in zip(PART_NAMES, base):
            if f"{{{k}}}" in replacement_ver:
                replacement_ver = replacement_ver.format(**{k: v})
    updated, count = re.subn(
        regex, replacement_ver, text, count=1
    )
    if count != 1:
        if relative in OPTIONAL_PATTERNS:
            print(f"update-version: missing version in "
                  f"optional file {relative}")
            return True
        else:
            print(f"update-version: error: version not found in "
                  f"{relative}", file=sys.stderr)
            return False
    if updated == text:
        print(f"update-version: unchanged {relative}")
        return True
    base = parse_base(version)
    prev_version = re.compile(regex).search(text).group(2)
    prev_base = parse_base(prev_version)
    if base < prev_base:
        print(f"update-version: error: new version ({version}) "
              f"is lower that previous version ({prev_version}) "
              f"in {relative}", file=sys.stderr)
        return False
    path.write_text(updated)
    print(f"update-version: updated {relative}: "
          f"{prev_version} -> {version}")
    return str(path.relative_to(root))


def version_from_pixi(root: Path) -> tuple[tuple, str]:
    base = version_from_file(root, "pixi.toml")
    if isinstance(base, bool):
        raise ValueError("update-version: failed to get version from "
                         "pixi.toml")
    return base, "version in pixi.toml"


def find_changelog_version(contents, version: str | None):
    if version is None:
        re_version = CHANGELOG_VERSION_HEADING
    else:
        re_version = re.compile(CHANGELOG_VERSION_PREFIX
                                + re.escape(version),
                                re.MULTILINE)
    return re_version.search(contents)


def remove_changelog_version(contents: str, version: str,
                             match: None = None) -> tuple[str, bool]:
    """Remove an existing changelog section for version, if present."""
    if match is None:
        match = find_changelog_version(contents, version=version)
        if match is None:
            return contents, False
    start = match.start() - 1  # New line

    # Find the next version heading after this one.
    next_match = CHANGELOG_VERSION_HEADING.search(contents, pos=match.end())
    if next_match is not None:
        end = next_match.start()
    else:
        end = len(contents)
        # Trim trailing whitespace at end of file but keep one newline.
        while end > start and contents[end - 1] in " \n\t":
            end -= 1
        if end > start:
            end += 1

    # Also remove a preceding blank line if removing the last section would
    # otherwise leave extra trailing blank lines, or if followed by another
    # section keep the blank line separation already present before next.
    if next_match is None:
        while start > 0 and contents[start - 1] in " \t":
            start -= 1
        if start > 0 and contents[start - 1] == "\n":
            # keep one blank line before EOF-trimmed content
            pass

    return contents[:start] + contents[end:], contents[start:end]


def update_changelog(root: Path, version: str,
                     overwrite: bool = False) -> bool:
    """Run git-cliff to prepend the unreleased changes for the new tag."""
    new_tag = f"v{version}"
    path = root / CHANGELOG_BASE
    contents = path.read_text()
    match = find_changelog_version(contents, version=version)
    if match is not None:
        if not overwrite:
            print(f"update-version: version {version} is "
                  f"already in {CHANGELOG_BASE}")
            return True
        updated, removed = remove_changelog_version(
            contents, version, match=match)
        if removed:
            path.write_text(updated)
            print(f"update-version: removed existing {version} entry "
                  f"from {CHANGELOG_BASE}")
    return run_and_check(
        ["git-cliff", "--unreleased", "--tag", new_tag,
         "--prepend", CHANGELOG_BASE],
        cwd=root,
    )


def release_notes(root: Path, version: str) -> str:
    r"""Create release notes by checking CHANGELOG for selected version
    and then falling back to git-cliff."""
    path = root / CHANGELOG_BASE
    out = None
    if path.exists():
        contents = path.read_text()
        _, existing = remove_changelog_version(contents, version)
        if existing:
            out = existing
    new_tag = f"v{version}"
    if not out:
        out = run_and_check(
            ["git-cliff", "--unreleased", "--tag", new_tag,
             "--strip", "all"],
            cwd=root,
            capture_output=True,
        )
    if out:
        match = find_changelog_version(out, version=version)
        assert match is not None
        nindent = None
        if match:
            idx = out.index("\n", match.end())
            out = out[(idx + 1):]
            nindent = len(match["indent"])
        if nindent is not None and nindent > 0:
            out_lines = out.splitlines()
            for x in out_lines:
                assert x[:nindent].isspace()
            out_lines = [x[nindent:] for x in out_lines]
            out = '\n'.join(out_lines)
        out = out.strip()
    return out


def commit_changes(root: Path, version: str, files: list[str],
                   push: bool = False) -> bool:
    """Stage and commit the given files."""
    new_tag = f"v{version}"
    if not run_and_check(["git", "add", *files], cwd=root):
        return False
    commit_msg = f"chore(release): prepare for {new_tag}"
    if not run_and_check(["git", "commit", "-m", commit_msg],
                         cwd=root):
        return False
    print(f"update-version: committed version bump for {new_tag}")
    if push:
        if not run_and_check(["git", "push"], cwd=root,
                             ask_user=f"Push updates for {new_tag}?"):
            return False
        print(f"update-version: pushed commit for {new_tag}")
    return True


def create_tag(root: Path, version: str, push: bool = False,
               tag_summary: str | None = None) -> bool:
    r"""Tag the release."""
    new_tag = f"v{version}"
    expected = default_branch(root)
    # Check that tag dosn't exist
    existing_tags = git_tags(root)
    if existing_tags is None:
        return False
    if new_tag in existing_tags:
        print(f"update-version: error: tag {new_tag} already "
              f"exists")
        return False
    if not tag_summary:
        try:
            tag_summary = input(f"Summary of tag {tag_summary}: ")
        except (EOFError, KeyboardInterrupt):
            tag_summary = ""
    tag_summary = tag_summary.strip()
    if not tag_summary:
        print("update-version: no tag summary provided by user")
        return False
    with branch_changed(root, expected, pull=True):
        notes = release_notes(root, version)
        if not notes:
            return False
        notes = tag_summary + '\n\n' + notes
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt") as tmp:
            tmp.write(notes)
            tmp.flush()
            print(notes)
            if not run_and_check(
                    ["git", "tag", "-a", new_tag, "--cleanup=verbatim",
                     "-F", tmp.name],
                    cwd=root,
                    ask_user=f"Create tag {new_tag}?"):
                return False
    print(f"update-version: created tag for {new_tag}")
    if push:
        if not run_and_check(["git", "push", "origin", new_tag],
                             cwd=root,
                             ask_user=f"Push tag {new_tag}?"):
            return False
        print(f"update-version: pushed tag for {new_tag}")
    return True


def create_release(root: Path, version: str) -> bool:
    r"""Create the release on GitHub."""
    new_tag = f"v{version}"
    existing_tags = git_tags(root, method="remote")
    if existing_tags is None:
        return False
    if new_tag not in existing_tags:
        existing_tags_local = git_tags(root, method="local")
        msg = (
            f"update-version: error: tag {new_tag} does not "
            f"exist on remote"
        )
        if existing_tags_local and new_tag in existing_tags_local:
            msg += ", but it does exist locally. Push the tag"
        print(msg, file=sys.stderr)
        return False
    if not run_and_check(
            ["gh", "release", "create", new_tag,
             "--notes-from-tag"],
            cwd=root,
            ask_user=f"Create release {new_tag} on GitHub?"):
        return False
    print(f"update-version: release tag for {new_tag}")
    return True


def has_uncommitted_changes(root: Path, relative: str | None = None) -> bool:
    """Return True if the file has staged or unstaged uncommitted changes."""
    args_path = []
    if relative is not None:
        args_path = ["--", relative]
    elif EXCLUDE_FROM_DIFF:
        exclude = [
            x for x in EXCLUDE_FROM_DIFF
            if (root / x).exists()
        ]
        if exclude:
            args_path = ["--", "."] + [f"':!{x}'" for x in exclude]
    for args in (
        ["git", "diff", "--quiet", "--exit-code",
         "--ignore-submodules=all"],
        ["git", "diff", "--cached", "--quiet", "--exit-code",
         "--ignore-submodules=all"],
    ):
        if not run_and_check(args + args_path, cwd=root, quiet=True):
            return True
    return False


def default_branch(root: Path) -> str | None:
    """Return the default branch name, or None if it cannot be determined."""
    out = run_and_check(
        ["git", "symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
        root=root,
        capture_output=True,
    )
    if out:
        branch = out.strip()
        if branch.startswith("origin/"):
            branch = branch[len("origin/"):]
        return branch
    out = run_and_check(
        ["git", "remote", "show", "origin"],
        root=root,
        capture_output=True,
    )
    if out:
        for line in out.splitlines():
            line = line.strip()
            if line.lower().startswith("head branch:"):
                return line.split(":", 1)[1].strip()
    raise RuntimeError(
        "update-version: error: cannot determine the default "
        "branch; ensure the 'origin' remote is configured")


def current_branch(root: Path) -> str | None:
    """Return the current branch name."""
    out = run_and_check(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        root=root,
        capture_output=True,
    )
    if out:
        return out.strip()
    raise RuntimeError(
        "update-version: error: cannot determine the current "
        "branch")


@contextlib.contextmanager
def changes_stashed(root: Path):
    branch = current_branch(root)
    stash = has_uncommitted_changes(root)
    if stash and not run_and_check(["git", "stash"], cwd=root):
        raise RuntimeError(f"Failed to stash changes on {branch}")
    try:
        yield
    finally:
        current = current_branch(root)
        if current != branch:
            raise RuntimeError(f"Failed to restore stashed "
                               f"changes on {branch} because the "
                               f"current branch is {current}")
        if stash and not run_and_check(["git", "stash", "pop"],
                                       cwd=root):
            raise RuntimeError(f"Failed to restore stashed "
                               f"changes on {branch}")


@contextlib.contextmanager
def branch_changed(root: Path, target: str, pull: bool = False):
    branch = current_branch(root)
    with changes_stashed(root):
        if ((branch != target
             and not run_and_check(["git", "checkout", target],
                                   cwd=root))):
            raise RuntimeError(f"Failed to checkout {target}")
        try:
            if pull and not run_and_check(["git", "pull",
                                           "origin", target],
                                          cwd=root):
                raise RuntimeError(f"Failed to pull changes to "
                                   f"{target}")
            yield
        finally:
            if ((branch != target
                 and not run_and_check(["git", "checkout", branch],
                                       cwd=root))):
                raise RuntimeError(f"Failed to checkout {branch}")


def refresh_branch_post_pr(root: Path) -> bool:
    r"""Pull changes from PR."""
    default = default_branch(root)
    branch = current_branch(root)
    with changes_stashed(root):
        with branch_changed(root, default, pull=True):
            pass
        if ((branch != default
             and not run_and_check(["git", "merge", default],
                                   cwd=root))):
            return False
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="update-version",
        description="Update the project version everywhere.",
    )
    parser.add_argument(
        "version",
        nargs="?",
        help=(
            f"explicit version to use (e.g. {EXAMPLE_VERSION}); "
            f"defaults to the next patch after the latest git tag"
        ),
    )
    parser.add_argument(
        "--changelog", nargs="?", const=True, default=False,
        choices=[True, False, "overwrite"],
        help=(
            "update CHANGELOG.md for the new tag using git-cliff; "
            "pass 'overwrite' to replace an existing entry for the version"
        ),
    )
    parser.add_argument(
        "--commit",  nargs="?", const=True, default=False,
        choices=[True, False, "push"],
        help="stage and commit the updated version files",
    )
    parser.add_argument(
        "--tag", nargs="?", const=True, default=False,
        choices=[True, False, "push"],
        help="Tag the release (pass push if the tag should be pushed)",
    )
    parser.add_argument(
        "--tag-summary", type=str,
        help="Summary message to attached to the tag.",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Create a release on GitHub",
    )
    parser.add_argument(
        "--refresh-post-pr",
        action="store_true",
        help="Refresh the current branch following a PR",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]

    if args.refresh_post_pr:
        if not refresh_branch_post_pr(root):
            return 1

    if args.commit:
        tracked = list(PATTERNS.keys())
        if args.changelog:
            tracked.append(CHANGELOG_BASE)
        dirty = [p for p in tracked if has_uncommitted_changes(root, p)]
        if dirty:
            print(
                "update-version: error: refusing to --commit because there "
                "are uncommitted changes in files that would be updated: "
                + ", ".join(dirty),
                file=sys.stderr,
            )
            return 1

    inc_version_part = None
    if args.version in PART_NAMES + ["none"]:
        inc_version_part = args.version
        args.version = None
    if args.version is not None:
        version = args.version
        if SEMVER.fullmatch(version) is None:
            parser.error(f"invalid version: {version}")
        source = "argument"
    else:
        try:
            base, source = (
                version_from_git(root) or version_from_pixi(root)
            )
        except (OSError, ValueError) as exc:
            print(f"update-version: error: cannot determine the "
                  f"next version: {exc}", file=sys.stderr)
            return 1
        version = next_version(base, part=inc_version_part)
        print(f"update-version: Next version: {version} (after "
              f"{source})")

    failed = False
    files_changed = []
    for relative in PATTERNS.keys():
        result = replace_version_in_file(root, relative, version)
        if isinstance(result, bool):
            if result is False:
                failed = True
            continue
        files_changed.append(result)
    if failed:
        return 1

    commit_files = list(files_changed)
    if args.changelog:
        path = root / CHANGELOG_BASE
        previous = (path.read_text() if path.exists() else "")
        if not update_changelog(root, version,
                                overwrite=(args.changelog == "overwrite")):
            return 1
        updated = (path.read_text() if path.exists() else "")
        if ((CHANGELOG_BASE not in commit_files
             and updated != previous)):
            commit_files.append(CHANGELOG_BASE)

    if commit_files:
        print(f"update-version: Updated version to {version} in "
              + ' '.join(commit_files))
    else:
        print("update-version: No files updated")

    if args.commit:
        if commit_files:
            if not commit_changes(root, version, commit_files,
                                  push=(args.commit == "push")):
                return 1
        else:
            print("update-version: version files already up to "
                  "date, nothing to commit.")
    if args.tag:
        if not create_tag(root, version, push=(args.tag == "push"),
                          tag_summary=args.tag_summary):
            return 1
    if args.release:
        if not create_release(root, version):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
