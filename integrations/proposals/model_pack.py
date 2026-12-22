"""Offline install, lookup, opening and removal of the pack pinned in local_menu.

Each pack lives in its own folder, named after the pinned sizes and hashes.
There is no "active" pointer to corrupt: the active pack is the folder that the
running code names, and a different pack never shares its files.

The public functions use one lock per store, so their file access never
overlaps. open_menu releases it before it parses or runs the model.
"""

from __future__ import annotations

import os
import re
import secrets
import stat
import time
from hashlib import sha256
from pathlib import Path
from typing import Sequence

from . import local_menu
from .store_lock import exclusive

_PACK = "menu-pack-"
_TEMP = "menu-pack-tmp-"
_MANAGED = re.compile(r"menu-pack-(?:tmp-)?[0-9a-f]{16}")


def _pack_path(store: Path) -> Path:
    pins = repr(sorted(local_menu.PACK_FILES.items()))
    return store / (_PACK + sha256(pins.encode()).hexdigest()[:16])


def _temp_path(store: Path) -> Path:
    return store / (_TEMP + secrets.token_hex(8))


def _require_removable(folder: Path) -> None:
    """Refuse links and unknown content, so nothing else is ever deleted."""
    info = os.lstat(folder)
    # Windows junctions look like ordinary folders except for this attribute.
    reparse = getattr(info, "st_file_attributes", 0) & 0x400
    if not stat.S_ISDIR(info.st_mode) or reparse:
        raise ValueError(f"Not a managed pack folder: {folder.name}")
    with os.scandir(folder) as entries:
        for entry in entries:
            if (entry.name not in local_menu.PACK_FILES
                    or not entry.is_file(follow_symlinks=False)):
                raise ValueError(f"Unexpected content in {folder.name}")


def _rename(source: Path, destination: Path) -> None:
    """Allow short-lived Windows directory handles to close under the lock."""
    for delay in (0.01, 0.03, 0.09, 0.27):
        try:
            os.rename(source, destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32):
                raise
            time.sleep(delay)
    os.rename(source, destination)


def _discard(folder: Path) -> None:
    """Rename first, so an interrupted deletion never leaves half a pack."""
    _require_removable(folder)
    doomed = _temp_path(folder.parent)
    _rename(folder, doomed)
    for name in local_menu.PACK_FILES:
        (doomed / name).unlink(missing_ok=True)
    doomed.rmdir()


def _discard_quietly(folder: Path) -> None:
    """Leftovers cost disk space only. remove_packs reports what stays."""
    try:
        _discard(folder)
    except (OSError, ValueError):
        pass


def _store_exists(store: Path) -> bool:
    """Only a missing store counts as empty. An unreadable one is an error."""
    try:
        os.stat(store)
    except FileNotFoundError:
        return False
    return True


def _managed(store: Path) -> list[Path]:
    return sorted(p for p in store.iterdir() if _MANAGED.fullmatch(p.name))


def _read_intact(folder: Path) -> dict[str, bytes] | None:
    """None means missing or altered. Other read errors are raised, because a
    pack that is merely locked or unreadable must not be treated as damaged."""
    try:
        return local_menu.read_pack(folder)
    except (FileNotFoundError, ValueError):
        return None


def _is_intact(folder: Path) -> bool:
    return _read_intact(folder) is not None


def installed_pack(store: Path) -> Path | None:
    """The folder of the installed pack, or None if no intact pack is installed.

    The answer can be out of date as soon as it is returned. Use open_menu to
    load the pack. Raises OSError if the store is busy, or cannot be locked or read.
    """
    if not _store_exists(store):
        return None
    folder = _pack_path(store)
    with exclusive(store):
        return folder if _is_intact(folder) else None


def open_menu(store: Path, names: Sequence[str]) -> local_menu.LocalMenu | None:
    """Load the installed pack, or return None if no intact pack is installed.

    Both files are read and checked under one lock, then parsed from memory
    after it is released. A removal or repair therefore happens entirely before
    or after the read, and never waits for the model.

    Raises ValueError for an invalid menu, and OSError if the store is busy or
    cannot be locked or read. Errors from the model libraries, including
    ImportError if one is missing, are passed on.
    """
    names = local_menu.checked_names(names)
    if not _store_exists(store):
        return None
    with exclusive(store):
        contents = _read_intact(_pack_path(store))
    if contents is None:
        return None
    return local_menu.LocalMenu._from_verified(contents, names)


def install_pack(source: Path, store: Path) -> Path:
    """Copy the pinned pack from a local folder into store.

    The source is verified in full before store is touched. Raises ValueError
    or OSError on failure and leaves every installed pack as it was.
    """
    contents = {}
    for name, pin in local_menu.PACK_FILES.items():
        # Opening a named pipe would wait forever.
        if not (source / name).is_file():
            raise ValueError(f"Missing model file: {name}")
        contents[name] = local_menu._verified(source / name, *pin)

    store.mkdir(parents=True, exist_ok=True)
    with exclusive(store):
        return _install_verified(contents, store)


def _install_verified(contents: dict[str, bytes], store: Path) -> Path:
    """Needs the lock: with it, every temporary folder found is abandoned."""
    for leftover in _managed(store):
        if leftover.name.startswith(_TEMP):
            _discard_quietly(leftover)

    target = _pack_path(store)
    if _is_intact(target):
        return target
    staged = _temp_path(store)
    staged.mkdir()
    try:
        for name, data in contents.items():
            # Write the verified bytes. The source is never opened again.
            with (staged / name).open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        if not _is_intact(staged):
            raise OSError("The staged model pack could not be read back")
        damaged = None
        if os.path.lexists(target):
            _require_removable(target)
            damaged = _temp_path(store)
            _rename(target, damaged)
        try:
            _rename(staged, target)
        except OSError:
            if damaged is not None:
                _rename(damaged, target)
            raise
    except BaseException:
        _discard_quietly(staged)
        raise
    if damaged is not None:
        _discard_quietly(damaged)
    return target


def remove_packs(store: Path) -> None:
    """Remove every managed pack and leftover. Safe to repeat.

    Other files in store, and store itself, are kept. If any managed folder
    holds something unexpected, raises ValueError before removing anything.
    """
    if not _store_exists(store):
        return
    with exclusive(store):
        folders = _managed(store)
        for folder in folders:
            _require_removable(folder)
        for folder in folders:
            _discard(folder)
