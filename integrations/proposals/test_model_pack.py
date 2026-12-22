import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from . import local_menu, model_pack, store_lock
from .model_pack import install_pack, installed_pack, open_menu, remove_packs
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


@contextmanager
def fake_libraries(on_step=lambda step: None):
    """Replace the model libraries. Yields the bytes that reach the parsers."""
    parsed = {}

    def from_str(text):
        on_step("tokenizer")
        parsed["tokenizer.json"] = text.encode()
        return mock.Mock()

    def session(weights, options, providers):
        on_step("session")
        parsed["model.onnx"] = weights
        return mock.Mock(get_inputs=lambda: [])

    def encode(menu, text):
        on_step("inference")
        return text

    modules = {
        "numpy": SimpleNamespace(stack=list),
        "onnxruntime": SimpleNamespace(SessionOptions=SimpleNamespace,
                                       InferenceSession=session),
        "tokenizers": SimpleNamespace(Tokenizer=SimpleNamespace(from_str=from_str)),
    }
    with (mock.patch.dict(sys.modules, modules),
          mock.patch.object(local_menu.LocalMenu, "_encode", encode)):
        yield parsed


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

    def test_rename_retries_only_transient_windows_errors_with_a_limit(self):
        busy = PermissionError("busy")
        busy.winerror = 5
        with (mock.patch.object(model_pack.time, "sleep") as wait,
              mock.patch.object(os, "rename", side_effect=[busy, None]) as rename):
            model_pack._rename(Path("old"), Path("new"))
            self.assertEqual(rename.call_count, 2)
            wait.assert_called_once()
        for error, attempts in ((busy, 5), (PermissionError("refused"), 1)):
            with (mock.patch.object(model_pack.time, "sleep"),
                  mock.patch.object(os, "rename", side_effect=error) as rename):
                with self.assertRaises(PermissionError):
                    model_pack._rename(Path("old"), Path("new"))
                self.assertEqual(rename.call_count, attempts)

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

    def test_open_menu_loads_the_same_bytes_as_a_direct_load(self):
        folder = install_pack(self.source, self.store)
        for load in (lambda: open_menu(self.store, ["Rice", "Soup"]),
                     lambda: local_menu.LocalMenu(folder, ["Rice", "Soup"])):
            with fake_libraries() as parsed:
                menu = load()
            self.assertIsInstance(menu, local_menu.LocalMenu)
            self.assertEqual(parsed, FIRST)
            self.assertEqual(menu._menu, ["Rice", "Soup"])

    def test_open_menu_without_an_intact_pack_never_reaches_a_parser(self):
        with fake_libraries() as parsed:
            self.assertIsNone(open_menu(self.store, ["Rice"]))
            self.assertFalse(self.store.exists())
            folder = install_pack(self.source, self.store)
            self.use(SECOND)
            self.assertIsNone(open_menu(self.store, ["Rice"]))
            self.use(FIRST)
            for damage in (lambda p: p.write_bytes(b"weights 0ne"), Path.unlink):
                damage(folder / "model.onnx")
                self.assertIsNone(open_menu(self.store, ["Rice"]))
        self.assertEqual(parsed, {})

    def test_open_menu_refuses_a_bad_menu_before_using_the_store(self):
        install_pack(self.source, self.store)
        with mock.patch.object(model_pack, "exclusive", side_effect=AssertionError):
            for names in ([], [""], ["a"] * 257, "Rice"):
                with self.subTest(len(names)), self.assertRaises(ValueError):
                    open_menu(self.store, names)

    def test_open_menu_reports_an_unreadable_pack(self):
        install_pack(self.source, self.store)
        with mock.patch.object(local_menu, "_verified", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                open_menu(self.store, ["Rice"])

    def test_pack_can_be_removed_or_repaired_at_every_step_of_loading(self):
        def remove(folder):
            remove_packs(self.store)

        def repair(folder):
            (folder / "model.onnx").write_bytes(b"damaged")
            install_pack(self.source, self.store)

        for step in ("tokenizer", "session", "inference"):
            for change, remains in ((remove, False), (repair, True)):
                with self.subTest(step, change=change.__name__):
                    folder = install_pack(self.source, self.store)
                    reached = []

                    def interfere(current):
                        if current == step:
                            reached.append(step)
                            change(folder)

                    # Without any waiting, this fails if the lock is still held.
                    with mock.patch.object(store_lock, "WAIT_SECONDS", 0):
                        with fake_libraries(interfere) as parsed:
                            menu = open_menu(self.store, ["Rice"])
                    self.assertEqual(reached, [step])
                    self.assertEqual(parsed, FIRST)
                    self.assertEqual(menu._menu, ["Rice"])
                    self.assertEqual(installed_pack(self.store) is not None, remains)

    def test_pack_cannot_be_removed_between_reading_its_files(self):
        install_pack(self.source, self.store)
        verified, blocked = local_menu._verified, []

        def interfere(path, size, digest):
            data = verified(path, size, digest)
            with self.assertRaises(TimeoutError):
                remove_packs(self.store)
            blocked.append(path.name)
            return data

        with (mock.patch.object(store_lock, "WAIT_SECONDS", 0),
              mock.patch.object(local_menu, "_verified", interfere),
              fake_libraries() as parsed):
            open_menu(self.store, ["Rice"])
        self.assertEqual(blocked, list(FIRST))
        self.assertEqual(parsed, FIRST)

    def test_library_failure_is_reported_and_leaves_the_pack_usable(self):
        install_pack(self.source, self.store)

        def fail(step):
            raise RuntimeError(step)

        with fake_libraries(fail), self.assertRaisesRegex(RuntimeError, "tokenizer"):
            open_menu(self.store, ["Rice"])
        with (mock.patch.dict(sys.modules, {"onnxruntime": None}),
              self.assertRaises(ImportError)):
            open_menu(self.store, ["Rice"])
        with mock.patch.object(store_lock, "WAIT_SECONDS", 0):
            self.assert_intact(FIRST)
