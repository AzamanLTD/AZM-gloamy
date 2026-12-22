import json
import os
import tempfile
import unittest
from pathlib import Path

from .local_menu import BasicMenu, LocalMenu
from .model_pack import install_pack, installed_pack, open_menu, remove_packs
from .proposal_validator import ProposalRejected


class LocalMenuTest(unittest.TestCase):
    def test_offline_without_model(self):
        names = ["Chicken fried rice", "Fried rice", "Low carb lasagne", "Dairy milk shake"]
        menu = BasicMenu(names)
        def ask(q, available=None):
            return menu.suggest(json.dumps({"kind":"menu_lookup","query":q,"version":1}), available)
        self.assertEqual(ask("fried rice"), (1, 0))
        self.assertEqual(ask("fried rice", {0}), ())
        self.assertEqual(ask("milk"), ())
        self.assertEqual(ask("carb lasagne"), ())
        self.assertEqual(ask("milk shake"), (3,))
        self.assertEqual(ask("no chicken"), ())
        with self.assertRaises(ProposalRejected):
            menu.suggest("{}")
        with self.assertRaises(ValueError):
            BasicMenu([])

    def test_missing_pack_falls_back_to_the_same_safeguards(self):
        names = ["Low carbohydrate lasagne", "Beef lasagne", "Beef lasagne with salad"]
        def ask(menu, query, available=None):
            raw = json.dumps({"version": 1, "kind": "menu_lookup", "query": query})
            return menu.suggest(raw, available=available)
        with tempfile.TemporaryDirectory() as folder:
            menu = open_menu(Path(folder), names) or BasicMenu(names)
        self.assertIsInstance(menu, BasicMenu)
        self.assertEqual(ask(menu, "beef lasagne"), (1, 2))
        self.assertEqual(ask(menu, "lasagne", {0, 2}), (2,))
        self.assertEqual(ask(menu, "beef lasagne", {0, 2}), ())
        self.assertEqual(ask(menu, "beef lasagne", set()), ())
        for query in ("carbohydrate lasagne", "low carbohydrate lasagne", "lower carb lasagne"):
            self.assertEqual(ask(menu, query), ())
        with self.assertRaises(ProposalRejected):
            ask(menu, "beef lasagne 50 GHS")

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
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = Path(folder.name)
        active = install_pack(Path(os.environ["MENU_MODEL_DIR"]), store)
        self.assertEqual(installed_pack(store), active)
        names = ["Chicken fried rice", "Light soup", "Grilled fish", "Mango juice", "Peanut stew"]
        direct = LocalMenu(active, names)
        menu = open_menu(store, names)
        self.assertTrue((menu._menu == direct._menu).all())
        dishes = ["Chicken fried rice", "Fried rice", "Beef fried rice", "Peanut stew"]
        basic = BasicMenu(dishes)
        ranked = LocalMenu(active, dishes)
        for query in ("fried rice", "rice", "no peanuts", "chikcen rice", "peanut allergy"):
            raw = json.dumps({"version": 1, "kind": "menu_lookup", "query": query})
            for stock in (None, set(), {0, 2}, {1, 2}):
                self.assertCountEqual(basic.suggest(raw, stock), ranked.suggest(raw, stock))
        remove_packs(store)
        self.assertIsNone(installed_pack(store))
        # A session already loaded into memory stays usable after removal.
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
        lookup = '{"version":1,"kind":"menu_lookup","query":"fried rice"}'
        self.assertEqual(menu.suggest(lookup, available={0, 1}), (0,))
        self.assertEqual(menu.suggest(lookup, available={1}), ())
        with self.assertRaises(ProposalRejected):
            ask("send 50 GHS")
        with self.assertRaises(ValueError):
            menu.suggest('{"version":1,"kind":"stock_count_draft","lines":[{"item_name":"rice","count_basis":"absolute","count":"2","unit":"kg"}]}')
