#!/usr/bin/env python3
"""Compare or borrow tooling shared with another repository.

Usage:
    python scripts/borrowed_tools.py diff
    python scripts/borrowed_tools.py diff --reverse
    python scripts/borrowed_tools.py diff ../other_repo
    python scripts/borrowed_tools.py borrow
    python scripts/borrowed_tools.py borrow ../other_repo
"""

from __future__ import annotations

import argparse
import difflib
import pdb
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

DEFAULT_OTHER_REPO = "../yggdrasil-rapidjson"
DIFF_FILES = ("pixi.toml", "pyproject.toml")
WORKFLOW_DIR = Path(".github") / "workflows"
BORROW_DIRS = ("githooks",)
BORROW_FILES = (
    "scripts/update_version.py",
    "cliff.toml",
    # ".github/workflows/test-suite.yml",
    # ".github/workflows/build-conda.yml",
    # ".github/workflows/publish-docs.yml",
    # ".github/workflows/publish-to-pypi.yml",
)
BORROWERS = (
    "yggdrasil-rapidjson",
    "yggdrasil-python-rapidjson",
    "simulatr",
    "hothouse",
    # "canopy_factory",
    # "YggInterface",
    # "yggJAGS",
    # "DeterminateNoduleModelPorts",
)
RST_CHANGELOG_NAMES = ("CHANGES.rst", "CHANGELOG.rst")
MD_CHANGELOG_NAMES = ("CHANGES.md", "CHANGELOG.md")
COPY_PIXI_PATHS = [
    # "feature.dev.tasks.changelog",
    "feature.dev.tasks.setup-hooks",
    "feature.dev.tasks.refresh-borrowed",
    "feature.dev.tasks.refresh-borrowed-downstream",
    "feature.dev.tasks.update-version",
]
# TODO:
#   - Paths that should only be updated from repo of same language
#   - Replacement of package name in pixi task contents
#   - Standardize the sphinx build in each repository (some are
#     using a nested source directory atm)
#   - Update changelog task to use update-version.py --changelog
#     since update-version.py supports files other than CHANGELOG.md
#   - Standardize location of conda recipe so build-conda can be
#     shared
COPY_PIXI_PATHS_PYTHON = [
    "feature.dev.tasks.lint",
    "feature.test.tasks.test",
    "feature.docs.tasks.docs",
    "feature.docs.tasks.doctest",
]


def add_other_repo_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "other_repo",
        nargs="?",
        default=DEFAULT_OTHER_REPO,
        help="repository to use (relative to this repository)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    diff_parser = subparsers.add_parser(
        "diff",
        help="display unified diffs for shared tooling",
    )
    add_other_repo_arg(diff_parser)
    diff_parser.add_argument(
        "--reverse",
        action="store_true",
        help="show changes from this repository to the other one",
    )
    diff_parser.add_argument(
        "--debug",
        action="store_true",
        help="enter python debugger after diff for each differing file",
    )

    borrow_parser = subparsers.add_parser(
        "borrow",
        help="copy shared tooling from the other repository",
    )
    add_other_repo_arg(borrow_parser)
    borrow_parser.add_argument(
        "--downstream",
        action="store_true",
        help="distribute the tooling from this repository downstream",
    )
    borrow_parser.add_argument(
        "--dont-include-this",
        action="store_true",
        help="Don't include this script in the borrowed files",
    )
    return parser


def resolve_other(repo: str, root: Path) -> Path:
    other = Path(repo)
    if not other.is_absolute():
        other = root / other
    return other.resolve()


def git_repo_info(directory: Path) -> dict | None:
    """Return the GitHub org/owner and name for the git repo
    containing directory."""
    directory = Path(directory).resolve()
    if directory.is_file():
        directory = directory.parent
    try:
        result = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    url = result.stdout.strip()
    if not url:
        return None
    # https://github.com/<owner>/<repo>.git or git@github.com:<owner>/<repo>.git
    match = re.search(
        r"github\.com[:/](?P<owner>[^/]+)/(?P<repo>[^/]+?)(?:\.git)?/?$",
        url
    )
    if match:
        return match.groupdict()
    # Generic: take the first path component after host for scp/ssh or https URLs.
    match = re.search(
        r"[:/](?P<owner>[^/]+)/(?P<repo>[^/]+)/?$",
        url
    )
    if match:
        return match.groupdict()
    return None


def read_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    return text.splitlines(keepends=True)


def file_pairs(root: Path, other: Path) -> list[tuple[str, Path, Path]]:
    pairs = []
    for relative in DIFF_FILES:
        pairs.append((relative, root / relative, other / relative))

    workflow_names = set()
    for base in (root, other):
        directory = base / WORKFLOW_DIR
        if directory.is_dir():
            for pattern in ("*.yml", "*.yaml"):
                workflow_names.update(
                    path.name
                    for path in directory.glob(pattern)
                    if path.is_file()
                )

    for name in sorted(workflow_names):
        relative = WORKFLOW_DIR / name
        pairs.append((str(relative), root / relative, other / relative))
    return pairs


def run_diff(root: Path, other: Path, reverse: bool,
             debug: bool = False) -> int:
    if other == root:
        return 0
    pairs = file_pairs(root, other)
    changed = []
    result = []
    for label, local_path, other_path in pairs:
        missing_msg = []
        if not local_path.is_file():
            missing_msg.append(
                f"{label} missing from local repository")
        if not other_path.is_file():
            missing_msg.append(
                f"{label} missing from other repository")
        if missing_msg:
            for msg in missing_msg:
                print(msg, file=sys.stderr)
            result.append(f"MISSING {label}")
            continue
        local_lines = read_lines(local_path)
        other_lines = read_lines(other_path)
        if reverse:
            fromfile, from_lines = str(local_path), local_lines
            tofile, to_lines = str(other_path), other_lines
        else:
            fromfile, from_lines = str(other_path), other_lines
            tofile, to_lines = str(local_path), local_lines

        diff = list(
            difflib.unified_diff(
                from_lines,
                to_lines,
                fromfile=fromfile,
                tofile=tofile,
            )
        )
        if not diff:
            print(f"same: {label}", file=sys.stderr)
            result.append(f"SAME    {label}")
            continue
        changed.append(label)
        result.append(f"DIFFER  {label}")
        print(f"diff: {label}", file=sys.stderr)
        sys.stdout.writelines(diff)
        if not diff[-1].endswith("\n"):
            print()
        print(f"diff: {label}", file=sys.stderr)
        if debug:
            pdb.set_trace()
    print(
        f"borrowed-tools: {len(changed)} of {len(pairs)} files "
        f"differ:\n    {'\n    '.join(result)}\n",
        file=sys.stderr,
    )
    return 0


def find_changelog(root: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        path = root / name
        if path.is_file():
            return path
    return None


def _read_source(source) -> str | None:
    if not source.is_file():
        print(
            f"borrowed-tools: error: missing file: {source}",
            file=sys.stderr,
        )
        return None
    return source.read_text(encoding="utf-8")


def _write_source(source: Path, contents: str) -> bool:
    print(f"adapted: {source.name}", file=sys.stderr)
    source.write_text(contents, encoding="utf-8")
    return True


def adapt_nothing(root: Path, source: Path, target: Path) -> bool:
    return True


def patch_nothing(root: Path, source: Path, target: Path) -> bool:
    return True


def adapt_update_version(root: Path, source: Path, target: Path) -> bool:
    pixi = root / "pixi.toml"
    contents = _read_source(target)
    if contents is None:
        return False
    with open(pixi, "rb") as fd:
        data = tomllib.load(fd)
    version = data["workspace"]["version"]
    example_version = ".".join([
        str(i) for i in range(1, len(version.split(".")) + 1)
    ])
    contents = contents.replace("1.2.3.4", example_version)
    # TODO: CMAKE_VERSION_VARIABLE
    return _write_source(target, contents)
    

def adapt_cliff(root: Path, source: Path, target: Path) -> bool:
    contents = _read_source(target)
    if contents is None:
        return False
    source_info = git_repo_info(source)
    target_info = git_repo_info(target)
    contents = contents.replace(
        f'repo = "{source_info["repo"]}"',
        f'repo = "{target_info["repo"]}"',
        1,
    )
    contents = contents.replace(
        f'owner = "{source_info["owner"]}"',
        f'owner = "{target_info["owner"]}"',
        1,
    )
    if (('rapidjson' in source_info["repo"]
         and 'rapidjson' not in target_info["repo"])):
        contents = contents.replace(rapidjson_comment(), "")
    # Do MD to RST
    rst_changelog = find_changelog(root, RST_CHANGELOG_NAMES)
    md_changelog = find_changelog(root, MD_CHANGELOG_NAMES)
    if rst_changelog and not md_changelog:
        contents = adapt_cliff_for_rst(
            contents, source_info, target_info)
    return _write_source(target, contents)


class TOMLWrapper:

    def __init__(self, data: dict | None = None):
        if data is None:
            data = {}
        self.data = data

    @classmethod
    def from_file(cls, fname: str):
        try:
            with open(fname, "rb") as fd:
                data = tomllib.load(fd)
        except BaseException:
            pdb.set_trace()
            raise
        return cls(data)

    def get(self, path):
        out = self.data
        for k in path.split('.'):
            out = out[k]
        return out

    def set(self, path, value):
        dst = self.data
        parts = path.split('.')
        for k in parts[:-1]:
            dst = dst[k]
        dst[parts[-1]] = value

    def write(self, fname: str = None):
        import tomli_w
        with open(fname, "wb") as fd:
            tomli_w.dump(self.data, fd)


def patch_pixi(root: Path, source: Path, target: Path) -> bool:
    if not (source.is_file() and target.is_file()):
        return False
    data_source = TOMLWrapper.from_file(source)
    data_target = TOMLWrapper.from_file(target)
    for k in COPY_PIXI_PATHS:
        v = data_source.get(k)
        data_target.set(k, v)
    data_target.write(target)
    return True


def find_adapt(source: Path, default = adapt_nothing) -> None | callable:
    name = f'adapt_{source.stem}'
    if name not in globals():
        return default
    return globals()[name]


def find_patch(source: Path, default = patch_nothing) -> None | callable:
    name = f'patch_{source.stem}'
    if name not in globals():
        return default
    return globals()[name]


def rapidjson_comment() -> str:
    return (
        "Because YggdrasilRapidJSON continues to merge updates from "
        "RapidJSON, the RapidJSON version is used with the addition of a "
        "EXTEN version after the PATCH version (i.e. MAJOR.MINOR.PATCH.EXTEN) "
        "to indicate the YggdrasilRapidJSON version. The EXTEN version will "
        "restart at 0 when/if RapidJSON increments their version.\n"
    )


def adapt_cliff_for_rst(content: str, source_info: dict,
                        target_info: dict) -> str:
    repo = target_info["repo"]
    rapidjson_comment_source = rapidjson_comment()
    rapidjson_comment_target = rapidjson_comment()
    if rapidjson_comment_source not in content:
        rapidjson_comment_source = ""
    if 'rapidjson' not in repo:
        rapidjson_comment_target = ""
    md_header = (
        'header = """\n'
        "# Change Log\n"
        "All notable changes to this project will be documented in this "
        "file.\n"
        "This project adheres to "
        "[Semantic Versioning](http://semver.org/).\n"
    ) + rapidjson_comment_source + (
        "\n<!-- git-cliff: end of header -->\n\n"
        '"""\n'
        'header_marker = "<!-- git-cliff: end of header -->"'
    )
    rst_header = (
        'header = """\n'
        "Changes\n-------\n\n"
        f"{repo}\n{'=' * len(repo)}\n\n"
        "All notable changes to this project will be documented in this "
        "file.\n"
        "This project adheres to "
        "`Semantic Versioning <http://semver.org/>`__.\n"
    ) + rapidjson_comment_target + (
        "\n.. git-cliff: end of header\n\n"
        '"""\n'
        'footer = ""\n'
        'header_marker = ".. git-cliff: end of header"'
    )
    content = content.replace(md_header, rst_header, 1)

    md_body = (
        'body = """\n'
        "{% if version %}\\\n"
        "    ## {{ version | trim_start_matches(pat=\"v\") }} - "
        "{{ timestamp | date(format=\"%Y-%m-%d\") }}\n"
        "{% else %}\\\n"
        "    ## unreleased\n"
        "{% endif %}\\\n"
        "{% for entry in commits | "
        "commit_groups(groups=commit_parsers_groups) %}"
        "\n"
        "    ### {{ entry.group | striptags | trim | upper_first }}"
        "\n"
        "    {% for commit in entry.commits %}\n"
        "        - {% if commit.scope %}*({{ commit.scope }})* "
        "{% endif %}\\\n"
        "            {% if commit.breaking %}[**breaking**] {% endif %}\\\n"
        "            {{ commit.message | upper_first }}\\\n"
        "    {% endfor %}\n"
        "{% endfor %}\n"
        '"""'
    )
    rst_body = (
        'body = """\n'
        "{% if version %}\\\n"
        "    {{ version | trim_start_matches(pat=\"v\") }} "
        "({{ timestamp | date(format=\"%Y-%m-%d\") }})\n"
        "    ~~~~~~~~~~~~~~~~~~~~~\n"
        "{% else %}\\\n"
        "    unreleased\n"
        "    ~~~~~~~~~~~~~~~~~~~~~\n"
        "{% endif %}\\\n"
        "{% for entry in commits | "
        "commit_groups(groups=commit_parsers_groups) %}"
        "\n"
        "    {{ entry.group | striptags | trim | upper_first }}"
        "\n"
        "    +++++++++++++++++++++\n"
        "    {% for commit in entry.commits %}\n"
        "        * {% if commit.scope %}*({{ commit.scope }})* "
        "{% endif %}\\\n"
        "            {% if commit.breaking %}[**breaking**] {% endif %}\\\n"
        "            {{ commit.message | upper_first }}\\\n"
        "    {% endfor %}\n"
        "{% endfor %}\n"
        '"""'
    )
    content = content.replace(
        "#{ pattern = '\\((\\w+\\s)?#([0-9]+)\\)', replace = \"([#${2}](<REPO>/issues/${2}))\"}",
        "#{ pattern = '\\((\\w+\\s)?#([0-9]+)\\)', replace = \"(`#${2} \\<<REPO>/issues/${2}\\>`_)\"}"
    )
    content = content.replace(md_body, rst_body, 1)
    content = content.replace(
        '# output = "CHANGELOG.md"',
        '# output = "CHANGES.rst"',
        1,
    )
    return content


def run_borrow(root: Path, other: Path,
               include_this: bool = False) -> int:
    if other == root:
        return 0
    if include_this:
        relative = "scripts/borrowed_tools.py"
        source = other / relative
        target = root / relative
        fadapt = find_adapt(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        print(f"copied: {relative}", file=sys.stderr)
        if not fadapt(root, source, target):
            return 1
        else:
            print(f"patched: {relative}", file=sys.stderr)
        if include_this is True:
            try:
                result = subprocess.run(
                    ["python", "scripts/borrowed_tools.py",
                     "borrow", str(other), "--dont-include-this"],
                    cwd=root,
                    check=False,
                )
            except OSError:
                return 1
            return result.returncode

    directories = []
    for relative in BORROW_DIRS:
        source = other / relative
        if not source.is_dir():
            print(
                f"borrowed-tools: error: missing directory: {source}",
                file=sys.stderr,
            )
            return 1
        directories.append((relative, source, root / relative,
                            find_adapt(source)))

    files = []
    for relative in BORROW_FILES:
        source = other / relative
        if source.is_file():
            files.append((relative, source, root / relative,
                          find_adapt(source)))
    if not files:
        print(
            f"borrowed-tools: error: missing script in {other}: "
            f"{BORROW_FILES}",
            file=sys.stderr,
        )
        return 1

    files_patch = []
    for relative in DIFF_FILES:
        source = other / relative
        target = root / relative
        if not (source.is_file() and target.is_file()):
            continue
        fpatch = find_patch(source, default=False)
        if fpatch is False:
            continue
        files_patch.append((relative, source, target, fpatch))

    failed = False
    for relative, source, target, fadapt in directories:
        shutil.copytree(source, target, dirs_exist_ok=True)
        print(f"copied: {relative}", file=sys.stderr)
        if not fadapt(root, source, target):
            failed = True
    for relative, source, target, fadapt in files:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        print(f"copied: {relative}", file=sys.stderr)
        if not fadapt(root, source, target):
            failed = True
    for relative, source, target, fpatch in files_patch:
        if not fpatch(root, source, target):
            failed = True
        else:
            print(f"patched: {relative}", file=sys.stderr)
    if failed:
        return 1
    return 0


def main() -> int:
    args = build_parser().parse_args()
    root = Path(__file__).resolve().parents[1]
    other = resolve_other(args.other_repo, root)

    if not other.is_dir():
        print(
            f"borrowed-tools: error: not a directory: {other}",
            file=sys.stderr,
        )
        return 1

    if args.command == "borrow":
        if args.downstream:
            failed = 0
            include_this = (
                "direct" if not args.dont_include_this
                else False
            )
            for borrower in BORROWERS:
                print(f"{80 * '='}\nBEGIN {borrower}")
                other = resolve_other(f"../{borrower}", root)
                if run_borrow(other, root,
                              include_this=include_this) != 0:
                    failed = 1
            print(80 * '=')
            return failed
        return run_borrow(root, other, include_this=(
            not args.dont_include_this))
    return run_diff(root, other, args.reverse, debug=args.debug)


if __name__ == "__main__":
    sys.exit(main())
