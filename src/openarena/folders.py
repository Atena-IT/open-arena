# License Apache 2.0: (c) 2026 Atena-Reply

"""Folders of files: what of one counts, the digest that says two are the same, and what `openarena push` sends of one.

Nothing here loads the engine's framework, which `push` never does (it takes a minute, and cannot load on Windows).
"""

from __future__ import annotations

import errno
import hashlib
import io
import os
import re
import zipfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

from openarena.masking import leaked

# What tools, file browsers and runs leave in a folder: none of it is a dataset's own.
_LEFT_BEHIND = {".git", ".open-arena", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".DS_Store", "Thumbs.db", "desktop.ini"}


def walk_files(folder, *, skip=None, follow_links=False):
    """Every file under `folder`, less what is `_LEFT_BEHIND` and the folder `skip` (a run's state, when inside it).

    `follow_links` goes wherever a linked folder or file leads. Without it no linked folder is entered, and a linked
    file counts only when it stays inside `folder`. Raises OSError for a folder it cannot list: a list short of files
    reads as files that are gone.
    """
    skip = None if skip is None else os.path.realpath(skip)
    root, folders = os.path.realpath(folder), [os.fspath(folder)]
    while folders:
        with os.scandir(folders.pop()) as listed:
            entries = list(listed)
        for entry in entries:
            # `._name`: what a Mac writes beside each file on a disk that keeps none of its attributes.
            if entry.name in _LEFT_BEHIND or entry.name.startswith("._"):
                continue
            # The type the listing gives: a `stat` or a `realpath` per file is a round trip each on a network disk.
            try:
                # A Windows junction is no symlink, and leads anywhere: entered only as a linked folder is.
                is_folder = entry.is_dir(follow_symlinks=follow_links) and (follow_links or not entry.is_junction())
                is_file = not is_folder and entry.is_file()
            except OSError as e:
                if e.errno not in (errno.ELOOP, errno.EACCES, errno.EPERM):
                    raise
                continue  # a link into itself, or into a folder that cannot be entered
            if is_folder:
                if skip is None or os.path.realpath(entry.path) != skip:
                    folders.append(entry.path)
            elif is_file and (follow_links or not entry.is_symlink() or Path(os.path.realpath(entry.path)).is_relative_to(root)):
                yield Path(entry.path)


def _is_text(head: bytes) -> bool:
    """What git takes for text: no NUL byte in the first 8000."""
    return b"\0" not in head[:8000]


def file_digest(path) -> str:
    """SHA-256 of a file's content, a text file's CRLF read as LF: a checkout with other line endings is the same file.
    Text is what `_is_text` says."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        chunk = file.read(1 << 20)
        text, held = _is_text(chunk), b""
        while chunk:
            if text:
                chunk = held + chunk
                held = b"\r" if chunk.endswith(b"\r") else b""  # its line feed may open the next read
                chunk = chunk[: len(chunk) - len(held)].replace(b"\r\n", b"\n")
            digest.update(chunk)
            chunk = file.read(1 << 20)
        digest.update(held)
    return digest.hexdigest()


# `folder_digest` of a folder with no file: the SHA-256 of nothing.
EMPTY_DIGEST = hashlib.sha256().hexdigest()


def folder_files(folder, *, without: Collection[str] = ()) -> dict[str, Path]:
    """The files of `folder` that count, `{path relative to it, with "/": file}` sorted by that path, less those `without` names."""
    found = {file.relative_to(folder).as_posix(): file for file in walk_files(folder)}
    return {path: found[path] for path in sorted(found) if path not in without}


def folder_digest(folder, *, without: Collection[str] = ()) -> str:
    """What `folder` holds, as one SHA-256 in lower-case hex: two folders with the same digest hold the same files.

    A platform computes it on the folders it keeps and `push` on this computer's, so its definition is a contract:

    - The files that count are those of `walk_files(folder)`, at any depth: all of them, less the names in `_LEFT_BEHIND`
      (a file, or a folder with all it holds) and names that start with `._`. No linked folder is entered, and a linked
      file counts, as the file it leads to, only when that is inside `folder`. A folder with no file does not count,
      nor does a file's mode or date: a script made executable, and not otherwise changed, is the same folder.
    - The folder is a task's own (the one with its `task.toml`), or for an environment `environments/<name>/environment/`,
      the build context and not the folder above it, `without` its `Dockerfile`.
    - `without` names paths to leave out, written as below.
    - A path is relative to `folder`, its parts joined with `/`, in the case and the Unicode form the disk has it.
    - Paths are sorted as Python sorts text (by code point, `B` before `a`), the whole path at once.
    - The hash is fed, for each path in that order, the path in UTF-8, one NUL byte, the 64 characters of the file's
      `file_digest` (which reads a text file's CRLF as LF), and one line feed. With no file it is fed nothing
      (`EMPTY_DIGEST`).
    """
    digest = hashlib.sha256()
    for path, file in folder_files(folder, without=without).items():
        digest.update(f"{path}\0{file_digest(file)}\n".encode("utf-8", "surrogateescape"))
    return digest.hexdigest()


@dataclass(frozen=True)
class Limits:
    """What the platform takes of one folder."""

    file_mb: int
    total_mb: int
    depth: int  # parts of a path, the file's name included


TASK_LIMITS = Limits(file_mb=20, total_mb=200, depth=12)
# The platform counts 8 with the `environment/` these files are under.
ENVIRONMENT_LIMITS = Limits(file_mb=5, total_mb=50, depth=7)
# The most one request to a platform holds, less the form around the zip.
MAX_ZIP_MB = 127
_ENV_FILE = re.compile(r"\.env(\..+)?|.+\.env|\.envrc|\.netrc|\.npmrc|\.pypirc", re.I)  # where tools read keys from
_ENV_TEMPLATE = re.compile(r"\.env\.(example|template|sample|dist)", re.I)
# A backslash the platform reads as `/`; a control character, or a byte that is no text, a zip or a page cannot hold.
_BAD_NAME = re.compile(r"[\\\x00-\x1f\x7f\ud800-\udfff]")
_SCRIPT = re.compile(r".+\.sh|Dockerfile(\..+)?|.+\.Dockerfile", re.I)
_KEY_FILE = re.compile(r"id_(rsa|dsa|ecdsa|ed25519)(_sk)?|.+\.(p12|pfx|ppk)", re.I)


def bad_links(folder) -> list[str]:
    """Each link under `folder` that would not travel: only one to a file inside the folder does, as that file."""
    root, bad = Path(os.path.realpath(folder)), []
    for base, folders, files in os.walk(folder):
        folders[:] = [f for f in folders if f not in _LEFT_BEHIND]
        for name in (*folders, *files):
            path = Path(base, name)
            if name in _LEFT_BEHIND or name.startswith("._") or not (path.is_symlink() or path.is_junction()):
                continue
            if not path.is_file() or not Path(os.path.realpath(path)).is_relative_to(root):
                bad.append(f"{path} is a link that leaves the folder, or leads to no file: put the files themselves there")
    return bad


def refusals(files: Mapping[str, Path], limits: Limits, secrets: Mapping[str, str]) -> list[str]:
    """Why `files` (`folder_files`) may not be sent, one sentence each with the file's path; `secrets` as `leaked` takes them."""
    out, total = [], 0
    for path, file in files.items():
        name, size = file.name, file.stat().st_size
        total += size
        if (_ENV_FILE.fullmatch(name) and not _ENV_TEMPLATE.fullmatch(name)) or _KEY_FILE.fullmatch(name):
            kind = "a file that keys are kept in (`.env` and the like)" if _ENV_FILE.fullmatch(name) else "a private key"
            out.append(f"{file} is {kind}, which does not leave this computer: move it out of the folder")
        elif len(path.split("/")) > limits.depth:
            out.append(f"{file} is over the {limits.depth} levels the platform takes")
        elif path != path.strip() or _BAD_NAME.search(path):
            out.append(f"{file} has a name the platform cannot keep: a backslash, a space at an end or a control character")
        elif size > limits.file_mb * 2**20:
            out.append(f"{file} is over the {limits.file_mb} MB the platform takes for one file")
        elif what := leaked(file.read_bytes(), secrets):
            out.append(f"{file} holds {what}: take it out of the file")
    if total > limits.total_mb * 2**20:
        out.append(f"the folder holds {total / 2**20:.0f} MB, over the {limits.total_mb} MB the platform takes")
    elif not out and total > MAX_ZIP_MB * 2**20 and len(zipped(files, "x")) > MAX_ZIP_MB * 2**20:
        out.append(f"the folder is over {MAX_ZIP_MB} MB once zipped, the most one request to the platform holds")
    return out


def zipped(files: Mapping[str, Path], under: str) -> bytes:
    """`files` (`folder_files`) as a zip, each at `<under>/<path>`, with its mode.

    What Linux runs goes with LF line endings, since it cannot run a script checked out with CRLF; any other file as it is."""
    buffer = io.BytesIO()
    # A date before 1980, which a zip cannot write, becomes 1980.
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as out:
        for path, file in files.items():
            data = file.read_bytes()
            info = zipfile.ZipInfo.from_file(file, f"{under}/{path}", strict_timestamps=False)
            if _is_text(data) and (_SCRIPT.fullmatch(file.name) or data.startswith(b"#!")):
                lf = data.replace(b"\r\n", b"\n")
                data = data if b"\r\n" in lf else lf  # `\r\r\n` would have another digest there, and go again at every push
            out.writestr(info, data, zipfile.ZIP_DEFLATED)
    return buffer.getvalue()
