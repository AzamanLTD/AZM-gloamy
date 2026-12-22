"""Overlap and crash tests with real processes. No model or network is needed."""

import errno
import multiprocessing
import os
import tempfile
import threading
import time
import unittest
from hashlib import sha256
from pathlib import Path
from unittest import mock

from . import local_menu, model_pack, store_lock
from .model_pack import install_pack, installed_pack, open_menu, remove_packs
from .store_lock import LOCK_NAME, exclusive
from .test_model_pack import fake_libraries

PACK = {"tokenizer.json": b"tokenizer" * 1_000, "model.onnx": b"weights" * 40_000}
PINS = {name: (len(data), sha256(data).hexdigest()) for name, data in PACK.items()}
LIMIT = 60  # Only reached when a test is failing.

# Spawn behaves the same on every platform and shares no descriptors.
CONTEXT = multiprocessing.get_context("spawn")


def _run(action, source, store):
    if action == "install":
        return install_pack(source, store).name
    if action == "check":
        folder = installed_pack(store)
        return folder and folder.name
    remove_packs(store)


def _worker(actions, source, store, start, results):
    local_menu.PACK_FILES = PINS
    start.wait(LIMIT)
    for action in actions:
        try:
            results.put((action, _run(action, source, store), None))
        except BaseException as error:
            results.put((action, None, (repr(error), getattr(error, "filename", None), getattr(error, "winerror", None))))


def _paused_worker(action, step, source, store, reached, resume, results):
    """Stop inside the locked section, at the first call of the given step."""
    local_menu.PACK_FILES = PINS
    owner = Path if step == "unlink" else model_pack.os
    original = getattr(owner, step)

    def pause(*args, **kwargs):
        # For a rename, stop once the old folder has been moved away.
        result = original(*args, **kwargs) if step == "rename" else None
        if not reached.is_set():
            reached.set()
            resume.wait(LIMIT)
        return result if step == "rename" else original(*args, **kwargs)

    setattr(owner, step, pause)
    try:
        results.put((action, _run(action, source, store), None))
    except BaseException as error:
        results.put((action, None, repr(error)))


def _marker_worker(store, marker, rounds, start, results):
    start.wait(LIMIT)
    try:
        for _ in range(rounds):
            with exclusive(store):
                marker.touch(exist_ok=False)  # fails if another holder is inside
                time.sleep(0.001)
                marker.unlink()
        results.put(None)
    except BaseException as error:
        results.put(repr(error))


class StoreLockTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = self.root / "packs"
        self.source = self.root / "source"
        self.source.mkdir()
        for name, data in PACK.items():
            (self.source / name).write_bytes(data)
        patch = mock.patch.object(local_menu, "PACK_FILES", PINS)
        patch.start()
        self.addCleanup(patch.stop)
        self.results = CONTEXT.Queue()

    def start(self, target, *args):
        process = CONTEXT.Process(target=target, args=args, daemon=True)
        process.start()
        self.addCleanup(process.join, LIMIT)
        self.addCleanup(process.kill)
        return process

    def start_paused(self, action, step):
        reached, resume = CONTEXT.Event(), CONTEXT.Event()
        process = self.start(_paused_worker, action, step, self.source, self.store,
                             reached, resume, self.results)
        self.assertTrue(reached.wait(LIMIT), "worker did not reach the pause")
        return process, resume

    def collect(self, count):
        return [self.results.get(timeout=LIMIT) for _ in range(count)]

    def names(self):
        return {p.name for p in self.store.iterdir()}

    def assert_only_an_intact_pack(self):
        folder = installed_pack(self.store)
        self.assertIsNotNone(folder)
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, PACK)
        self.assertEqual(self.names(), {folder.name, LOCK_NAME})

    def test_busy_store_times_out_without_changes(self):
        process, resume = self.start_paused("install", "fsync")
        before = self.names()
        with mock.patch.object(store_lock, "WAIT_SECONDS", 0.2):
            for action in ("install", "check", "remove"):
                with self.subTest(action), self.assertRaises(TimeoutError):
                    _run(action, self.source, self.store)
        self.assertEqual(self.names(), before)
        resume.set()
        self.assertEqual([r[2] for r in self.collect(1)], [None])
        process.join(LIMIT)
        self.assert_only_an_intact_pack()

    def test_overlapping_call_waits_for_a_running_install(self):
        for action in ("install", "check", "remove"):
            with self.subTest(action):
                remove_packs(self.store)
                _, resume = self.start_paused("install", "fsync")
                before = self.names()
                waiting = threading.Event()
                try_lock = store_lock._try_lock

                def report(descriptor):
                    taken = try_lock(descriptor)
                    if not taken:
                        waiting.set()
                    return taken

                outcome = []
                thread = threading.Thread(target=lambda: outcome.append(
                    _run(action, self.source, self.store)))
                with mock.patch.object(store_lock, "_try_lock", report):
                    thread.start()
                    self.assertTrue(waiting.wait(LIMIT))
                    self.assertEqual(self.names(), before)
                    resume.set()
                    thread.join(LIMIT)
                (_, installed, error), = self.collect(1)
                self.assertIsNone(error)
                if action == "remove":
                    self.assertEqual(outcome, [None])
                    self.assertEqual(self.names(), {LOCK_NAME})
                else:
                    self.assertEqual(outcome, [installed])
                    self.assert_only_an_intact_pack()

    def test_open_menu_waits_for_a_running_repair_or_removal(self):
        # Both workers stop after the old folder has been moved away.
        for action, step in (("install", "rename"), ("remove", "unlink")):
            with self.subTest(action):
                folder = install_pack(self.source, self.store)
                if action == "install":
                    (folder / "model.onnx").write_bytes(b"damaged")
                _, resume = self.start_paused(action, step)
                self.assertFalse(folder.exists())
                try_lock = store_lock._try_lock
                refusals = []

                def report(descriptor):
                    taken = try_lock(descriptor)
                    if not taken:
                        refusals.append(descriptor)
                        resume.set()
                    return taken

                with (mock.patch.object(store_lock, "_try_lock", report),
                      fake_libraries() as parsed):
                    menu = open_menu(self.store, ["Rice"])
                self.assertTrue(refusals)
                self.assertEqual([r[2] for r in self.collect(1)], [None])
                self.assertEqual(menu is not None, action == "install")
                self.assertEqual(parsed, PACK if action == "install" else {})

    def test_open_menu_among_many_changes_is_complete_or_none(self):
        install_pack(self.source, self.store)
        start = CONTEXT.Event()
        workers = [self.start(_worker, ["remove", "install"] * 15, self.source,
                              self.store, start, self.results) for _ in range(3)]
        start.set()
        while any(worker.is_alive() for worker in workers) and self.results.empty():
            time.sleep(0.001)
        for _ in range(60):
            with fake_libraries() as parsed:
                menu = open_menu(self.store, ["Rice"])
            self.assertEqual(parsed, {} if menu is None else PACK)
        outcomes = self.collect(90)
        self.assertEqual([o for o in outcomes if o[2] is not None], [])

    def test_killed_holder_releases_the_lock_and_is_cleaned_up(self):
        cases = {
            "install": ("install", "fsync"),
            "repair": ("install", "rename"),
            "remove": ("remove", "unlink"),
        }
        for label, (action, step) in cases.items():
            for recovery in ("install", "remove"):
                with self.subTest(label, recovery=recovery):
                    remove_packs(self.store)
                    if label != "install":
                        folder = install_pack(self.source, self.store)
                    if label == "repair":
                        (folder / "model.onnx").write_bytes(b"damaged")
                    process, _ = self.start_paused(action, step)
                    process.kill()
                    process.join(LIMIT)
                    self.assertTrue(any("-tmp-" in name for name in self.names()))
                    self.assertIsNone(installed_pack(self.store))
                    _run(recovery, self.source, self.store)
                    if recovery == "install":
                        self.assert_only_an_intact_pack()
                    else:
                        self.assertEqual(self.names(), {LOCK_NAME})

    def test_many_processes_never_fail_or_leave_partial_packs(self):
        self.store.mkdir()
        plans = [["install", "check"] * 8, ["install", "install"] * 8,
                 ["remove", "install"] * 8, ["check", "remove"] * 8] * 2
        start = CONTEXT.Event()
        for plan in plans:
            self.start(_worker, plan, self.source, self.store, start, self.results)
        start.set()
        outcomes = self.collect(sum(map(len, plans)))
        self.assertEqual([o for o in outcomes if o[2] is not None], [])
        self.assertLessEqual(len(self.names()), 2)
        install_pack(self.source, self.store)
        self.assert_only_an_intact_pack()

    def test_simultaneous_first_installs_create_one_pack(self):
        start = CONTEXT.Event()
        for _ in range(6):
            self.start(_worker, ["install"], self.source, self.store, start, self.results)
        start.set()
        outcomes = self.collect(6)
        self.assertEqual(len(set(outcomes)), 1, outcomes)
        self.assertIsNone(outcomes[0][2])
        self.assert_only_an_intact_pack()

    def test_lock_admits_one_process_at_a_time(self):
        self.store.mkdir()
        start = CONTEXT.Event()
        for _ in range(4):
            self.start(_marker_worker, self.store, self.root / "marker", 25,
                       start, self.results)
        start.set()
        self.assertEqual(self.collect(4), [None] * 4)

    def test_lock_excludes_the_same_process_and_is_released_after_an_error(self):
        self.store.mkdir()
        with self.assertRaises(KeyError):
            with exclusive(self.store):
                with mock.patch.object(store_lock, "WAIT_SECONDS", 0):
                    with self.assertRaises(TimeoutError):
                        installed_pack(self.store)
                raise KeyError
        self.assertIsNone(installed_pack(self.store))

    def test_store_that_cannot_be_locked_is_left_alone(self):
        folder = install_pack(self.source, self.store)
        (folder / "model.onnx").write_bytes(b"damaged")
        error = OSError(errno.ENOLCK, "locks are not available")
        with mock.patch.object(store_lock, "_try_lock", side_effect=error):
            for action in ("install", "check", "remove"):
                with self.subTest(action), self.assertRaises(OSError) as caught:
                    _run(action, self.source, self.store)
                self.assertEqual(caught.exception.errno, errno.ENOLCK)
        self.assertEqual((folder / "model.onnx").read_bytes(), b"damaged")

    def test_lock_path_that_is_not_a_plain_file_is_refused(self):
        folder = install_pack(self.source, self.store)
        (self.store / LOCK_NAME).unlink()
        (self.store / LOCK_NAME).mkdir()
        for action in ("install", "check", "remove"):
            with self.subTest(action), self.assertRaises(OSError):
                _run(action, self.source, self.store)
        self.assertTrue((folder / "model.onnx").exists())

    @unittest.skipIf(os.name == "nt", "Windows refuses to delete an open lock file")
    def test_replaced_or_linked_lock_file_is_refused(self):
        folder = install_pack(self.source, self.store)
        path = self.store / LOCK_NAME
        try_lock = store_lock._try_lock

        def replace_first(descriptor):
            path.unlink()
            path.touch()
            return try_lock(descriptor)

        with mock.patch.object(store_lock, "_try_lock", replace_first):
            with self.assertRaisesRegex(OSError, "replaced"):
                remove_packs(self.store)
        path.unlink()
        path.symlink_to(self.root / "elsewhere")
        with self.assertRaises(OSError):
            remove_packs(self.store)
        self.assertFalse((self.root / "elsewhere").exists())
        self.assertTrue((folder / "model.onnx").exists())
