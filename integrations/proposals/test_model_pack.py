import os
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest import mock

from . import local_menu, model_pack
from .model_pack import install_pack, installed_pack, remove_packs
from .store_lock import LOCK_NAME

FIRST = {"tokenizer.json": b"tokenizer one", "model.onnx": b"weights one"}
SECOND = {"tokenizer.json": b"tokenizer two", "model.onnx": b"weights two"}


def pins(files):
    return {name: (len(data), sha256(data).hexdigest()) for name, data in files.items()}


def write(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return folder


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() if p.is_file() else None
            for p in folder.rglob("*")}


class ModelPackTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = self.root / "data" / "packs"
        self.source = write(self.root / "source", FIRST)
        self.use(FIRST)

    def use(self, files):
        """Act as a release of the code that pins these files."""
        patch = mock.patch.object(local_menu, "PACK_FILES", pins(files))
        patch.start()
        self.addCleanup(patch.stop)

    def assert_intact(self, files):
        folder = installed_pack(self.store)
        self.assertIsNotNone(folder)
        self.assertEqual(snapshot(folder), files)

    def assert_store_holds(self, *names):
        """Exactly these entries and the lock file."""
        self.assertEqual({p.name for p in self.store.iterdir()}, {*names, LOCK_NAME})

    def test_install_copies_only_pinned_files_and_survives_source_removal(self):
        write(self.source, {"setup.py": b"raise SystemExit", "notes.txt": b"x"})
        folder = install_pack(self.source, self.store)
        for path in self.source.iterdir():
            path.unlink()
        self.assertEqual(folder, installed_pack(self.store))
        self.assert_intact(FIRST)
        self.assert_store_holds(folder.name)

    def test_missing_store_has_no_pack_and_is_not_created(self):
        self.assertIsNone(installed_pack(self.store))
        remove_packs(self.store)
        self.assertFalse(self.store.exists())

    def test_bad_first_install_does_not_touch_storage(self):
        (self.source / "model.onnx").write_bytes(b"weights 0ne")
        with self.assertRaises(ValueError):
            install_pack(self.source, self.store)
        self.assertFalse(self.store.exists())

    def test_bad_update_keeps_the_previous_pack(self):
        install_pack(self.source, self.store)
        before = snapshot(self.store)
        self.use(SECOND)
        bad = {
            "missing": {"tokenizer.json": SECOND["tokenizer.json"]},
            "empty": {**SECOND, "model.onnx": b""},
            "truncated": {**SECOND, "model.onnx": SECOND["model.onnx"][:-1]},
            "extended": {**SECOND, "model.onnx": SECOND["model.onnx"] + b"x"},
            "altered": {**SECOND, "model.onnx": b"weights tw0"},
            "previous": FIRST,
        }
        for label, files in bad.items():
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    install_pack(write(self.root / label, files), self.store)
                self.assertEqual(snapshot(self.store), before)
                self.assertIsNone(installed_pack(self.store))
        self.use(FIRST)
        self.assert_intact(FIRST)

    def test_update_keeps_the_previous_pack_for_rollback(self):
        install_pack(self.source, self.store)
        self.use(SECOND)
        install_pack(write(self.root / "second", SECOND), self.store)
        self.assert_intact(SECOND)
        self.use(FIRST)
        self.assert_intact(FIRST)

    def test_failed_write_or_rename_keeps_the_previous_pack(self):
        install_pack(self.source, self.store)
        before = snapshot(self.store)
        self.use(SECOND)
        second = write(self.root / "second", SECOND)
        rename = os.rename

        def refuse_final(old, new):
            if not Path(new).name.startswith("menu-pack-tmp-"):
                raise PermissionError("in use")
            rename(old, new)

        for name, effect in (("fsync", OSError("disk full")), ("rename", refuse_final)):
            with self.subTest(name):
                with mock.patch.object(model_pack.os, name, side_effect=effect):
                    with self.assertRaises(OSError):
                        install_pack(second, self.store)
                self.assertEqual(snapshot(self.store), before)

    def test_copy_that_changes_on_disk_is_not_installed(self):
        install_pack(self.source, self.store)
        before = snapshot(self.store)
        self.use(SECOND)
        with mock.patch.object(model_pack.os, "fsync", lambda fd: os.ftruncate(fd, 1)):
            with self.assertRaisesRegex(OSError, "read back"):
                install_pack(write(self.root / "second", SECOND), self.store)
        self.assertEqual(snapshot(self.store), before)

    def test_process_killed_mid_install_keeps_the_pack_and_is_cleaned_later(self):
        install_pack(self.source, self.store)
        second = write(self.root / "second", SECOND)
        # Exit without any cleanup once the first staged file is on disk.
        script = (
            "import os, sys; from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from proposals import local_menu, model_pack\n"
            f"local_menu.PACK_FILES = {pins(SECOND)!r}\n"
            "model_pack.os.fsync = lambda fd: os._exit(9)\n"
            "model_pack.install_pack(Path(sys.argv[2]), Path(sys.argv[3]))\n")
        done = subprocess.run([sys.executable, "-I", "-B", "-c", script,
                               str(Path(__file__).resolve().parents[1]),
                               str(second), str(self.store)], timeout=60)
        self.assertEqual(done.returncode, 9)
        self.assertEqual(len(list(self.store.iterdir())), 3)  # two folders, the lock
        self.assert_intact(FIRST)
        self.use(SECOND)
        self.assertIsNone(installed_pack(self.store))
        install_pack(second, self.store)
        self.assert_intact(SECOND)
        self.assertEqual(len(list(self.store.iterdir())), 3)  # two folders, the lock
        self.use(FIRST)
        self.assert_intact(FIRST)

    def test_reinstall_is_a_no_op_when_intact(self):
        folder = install_pack(self.source, self.store)
        with mock.patch.object(model_pack.os, "rename", side_effect=AssertionError):
            self.assertEqual(install_pack(self.source, self.store), folder)

    def test_damaged_pack_is_refused_then_repaired(self):
        folder = install_pack(self.source, self.store)
        for damage in (lambda p: p.write_bytes(b"weights 0ne"), Path.unlink):
            damage(folder / "model.onnx")
            self.assertIsNone(installed_pack(self.store))
            install_pack(self.source, self.store)
            self.assert_intact(FIRST)
            self.assert_store_holds(folder.name)

    def test_failed_repair_puts_the_existing_folder_back(self):
        folder = install_pack(self.source, self.store)
        (folder / "model.onnx").write_bytes(b"damaged")
        before = snapshot(self.store)
        rename, failed = os.rename, []

        def fail_once(old, new):
            if Path(new) == folder and not failed:
                failed.append(old)
                raise PermissionError("in use")
            rename(old, new)

        with mock.patch.object(model_pack.os, "rename", side_effect=fail_once):
            with self.assertRaises(PermissionError):
                install_pack(self.source, self.store)
        self.assertEqual(snapshot(self.store), before)

    def test_unreadable_pack_is_not_treated_as_damaged(self):
        folder = install_pack(self.source, self.store)
        before = snapshot(self.store)
        verified = local_menu._verified

        def locked(path, size, digest):
            if path.parent == folder:
                raise PermissionError("locked")
            return verified(path, size, digest)

        with mock.patch.object(local_menu, "_verified", locked):
            with self.assertRaises(PermissionError):
                installed_pack(self.store)
            with self.assertRaises(PermissionError):
                install_pack(self.source, self.store)
        self.assertEqual(snapshot(self.store), before)

    def test_remove_deletes_every_pack_and_nothing_else(self):
        install_pack(self.source, self.store)
        self.use(SECOND)
        install_pack(write(self.root / "second", SECOND), self.store)
        write(self.store / ("menu-pack-tmp-" + "0" * 16), {"model.onnx": b"part"})
        write(self.store / "menu-pack-notes", {"model.onnx": b"keep"})
        (self.store / "settings.json").write_bytes(b"keep")
        for _ in range(2):
            remove_packs(self.store)
            self.assertIsNone(installed_pack(self.store))
            self.assertEqual(snapshot(self.store), {
                "menu-pack-notes": None, "menu-pack-notes/model.onnx": b"keep",
                "settings.json": b"keep", LOCK_NAME: b""})
        self.assertTrue((self.source / "model.onnx").exists())

    def test_unexpected_content_blocks_removal_and_repair_without_changes(self):
        install_pack(self.source, self.store)
        self.use(SECOND)
        folder = install_pack(write(self.root / "second", SECOND), self.store)
        # Sorts first, so removal reaches it before the unexpected file.
        write(self.store / ("menu-pack-" + "0" * 16), SECOND)
        (folder / "extra.txt").write_bytes(b"keep")
        (folder / "model.onnx").write_bytes(b"damaged")
        before = snapshot(self.store)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            remove_packs(self.store)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            install_pack(self.root / "second", self.store)
        self.assertEqual(snapshot(self.store), before)

    def test_interrupted_removal_leaves_no_usable_pack_and_can_be_retried(self):
        install_pack(self.source, self.store)
        with mock.patch.object(Path, "unlink", side_effect=PermissionError("in use")):
            with self.assertRaises(PermissionError):
                remove_packs(self.store)
        self.assertIsNone(installed_pack(self.store))
        remove_packs(self.store)
        self.assert_store_holds()

    def test_linked_folder_is_never_followed_for_deletion(self):
        folder = install_pack(self.source, self.store)
        remove_packs(self.store)
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(self.source), str(folder))
        else:
            folder.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Not a managed"):
            remove_packs(self.store)
        self.assertEqual(snapshot(self.source), FIRST)
        folder.rmdir() if os.name == "nt" else folder.unlink()

    def test_menu_verifies_the_installed_pack_again(self):
        folder = install_pack(self.source, self.store)
        (folder / "model.onnx").write_bytes(b"weights 0ne")
        with self.assertRaisesRegex(ValueError, "Unrecognised"):
            local_menu.LocalMenu(folder, ["Rice"])
