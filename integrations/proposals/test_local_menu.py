import json
import os
import tempfile
import unittest
from pathlib import Path

from .local_menu import LocalMenu
from .proposal_validator import ProposalRejected


class LocalMenuTest(unittest.TestCase):
    def test_refuses_an_unverified_pack_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "tokenizer.json").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Unrecognised"):
                LocalMenu(path, ["Rice"])

    def test_empty_or_oversized_menu(self):
        for names in ([], [""], ["a"] * 257, "Rice"):
            with self.assertRaises(ValueError):
                LocalMenu(Path("."), names)

    @unittest.skipUnless(os.getenv("MENU_MODEL_DIR"), "Optional local model pack")
    def test_local_pack(self):
        menu = LocalMenu(Path(os.environ["MENU_MODEL_DIR"]),
                         ["Chicken fried rice", "Light soup", "Grilled fish", "Mango juice", "Peanut stew"])
        def ask(q):
            return menu.suggest(json.dumps({"kind":"menu_lookup","query":q,"version":1}))
        for index, name in enumerate(["fried rice", "light soup", "grilled fish", "mango juice"]):
            self.assertEqual(ask(name)[0], index)
        self.assertEqual(ask("bus station"), ())
        self.assertEqual(ask("groundnut soup"), ())
        self.assertEqual(ask("rice with chicken"), (0,))
        for query in ("no peanuts", "peanut allergy", "without chicken",
                      "nut free", "vegetarian chicken", "avoid fish"):
            self.assertEqual(ask(query), ())
        with self.assertRaises(ProposalRejected):
            ask("send 50 GHS")
        with self.assertRaises(ValueError):
            menu.suggest('{"version":1,"kind":"stock_count_draft","lines":[{"item_name":"rice","count_basis":"absolute","count":"2","unit":"kg"}]}')
