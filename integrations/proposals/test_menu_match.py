import unittest

from .menu_match import MenuWords

MENU = (
    "Jollof rice", "Jollof rice with chicken", "Beef jollof", "Jollof spaghetti",
    "Tuna sandwich", "Egg sandwich", "Crème brûlée", "Shepherd's pie", "Mac & cheese",
    "Bottled water", "Beef burger without cheese", "Dairy-free ice cream",
    "Vegan burger", "Halal lamb wrap", "Eggless cake", "Roast duck", "Creamy pasta",
    "Hot chocolate", "Boneless wings", "Sugar free cola", "Mock crab roll",
)


class MenuWordsTest(unittest.TestCase):
    def setUp(self):
        self.menu = MenuWords(MENU)

    def names(self, query, available=None):
        exact, wider = self.menu.find(query, available)
        return [MENU[i] for i in exact + wider]

    def assert_finds(self, cases):
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(self.names(query), expected)

    def assert_declines(self, queries):
        self.assert_finds({query: [] for query in queries})

    def test_find_accepts_ordinary_request_phrases(self):
        self.assert_finds({
            "i want beef jollof": ["Beef jollof"],
            "can i get the tuna sandwich please": ["Tuna sandwich"],
            "i'd like to order some hot chocolate": ["Hot chocolate"],
            "do you have water": ["Bottled water"],
        })

    def test_find_folds_plurals_accents_and_apostrophes(self):
        self.assert_finds({
            "tuna sandwiches": ["Tuna sandwich"],
            "creme brulee": ["Crème brûlée"],
            "shepherds pie": ["Shepherd's pie"],
            "shepherd\u2019s pies": ["Shepherd's pie"],
            "mac and cheese": ["Mac & cheese"],
            "boneless wing": ["Boneless wings"],
        })

    def test_find_corrects_one_slip_in_a_long_word(self):
        self.assert_finds({
            "jolof spagetti": ["Jollof spaghetti"],
            "choclate": ["Hot chocolate"],
            "sandwcih": ["Tuna sandwich", "Egg sandwich"],
        })

    def test_find_does_not_correct_one_word_into_another(self):
        self.assert_declines(["toast duck", "cream pasta", "waiter", "muck", "beer jollof"])

    def test_find_returns_the_exact_name_before_longer_names(self):
        self.assertEqual(self.menu.find("jollof rice"), ((0,), (1,)))

    def test_find_declines_when_too_many_dishes_match(self):
        self.assert_declines(["jollof"])
        crowded = MenuWords(["Soup", "Egg soup", "Fish soup", "Crab soup"])
        self.assertEqual(crowded.find("soup"), ((0,), ()))

    def test_find_declines_vague_combined_and_off_menu_requests(self):
        self.assert_declines([
            "the", "i want", "hot", "something nice", "tuna or egg sandwich",
            "tuna sandwich and water", "two tuna sandwiches", "pizza", "chicken sandwich",
            "cancel the hot chocolate", "i want to cancel the hot chocolate",
        ])

    def test_find_declines_restrictions_even_if_a_name_contains_them(self):
        self.assert_declines([
            "vegan burger", "vegans burger", "vegn burger", "halal lamb wrap",
            "halaal lamb wrap", "eggless cake", "sugar free cola", "dairyfree ice cream",
            "jollof rice no chicken", "i don't want water", "i don\u2019t want water",
            "is the tuna sandwich safe", "healthy wrap", "low sugar cola",
            "peanut allergy", "plant based burger",
        ])

    def test_find_never_offers_a_dish_for_something_its_name_rules_out(self):
        self.assert_declines([
            "cheese burger", "dairy ice cream", "egg cake", "sugar cola", "crab roll"])

    def test_find_treats_every_reduced_claim_as_a_restriction(self):
        for claim, food in (
            ("Low carb", "carb"), ("Low-carb", "carbs"), ("Lowcarb", "carb"),
            ("Lower carb", "carb"), ("Lowest carb", "carb"), ("Fewer carbs", "carbs"),
            ("Low carbohydrate", "carbohydrate"), ("Reduced-carbohydrates", "carbohydrate"),
            ("Zero carbohydrate", "carbohydrate"), ("0 carb", "carb"), ("Light carb", "carb"),
            ("Low in carbs", "carb"), ("Low net carb", "carb"), ("Very low carb", "carb"),
            ("Low cal", "cal"), ("Low calories", "calorie"), ("Low gluten", "gluten"),
            ("Low dairy", "dairy"), ("Low lactose", "lactose"), ("Half sugar", "sugar"),
        ):
            with self.subTest(claim=claim):
                menu = MenuWords([f"{claim} lasagne", "Beef lasagne"])
                self.assertEqual(menu.find(f"{food} lasagne"), ((), ()))
                self.assertEqual(menu.find(f"{claim} lasagne"), ((), ()))
                self.assertEqual(menu.find("lasagne"), ((), (1,)))
                # The claim is also declined if the menu never makes it.
                self.assertEqual(MenuWords(["Lasagne"]).find(f"{claim} lasagne"), ((), ()))

    def test_find_keeps_dishes_whose_names_only_resemble_a_reduced_claim(self):
        for name in ("Light soup", "Half chicken", "Salt and pepper squid", "Sugar doughnut",
                     "Slow roast lamb", "Carbonara", "Yellow curry", "Light calamari",
                     "Cauliflower fritters", "Flower salt caramel"):
            with self.subTest(name=name):
                self.assertEqual(MenuWords([name]).find(name.lower()), ((0,), ()))

    def test_find_limits_results_to_available_positions(self):
        self.assertEqual(self.names("sandwich", {4}), ["Tuna sandwich"])
        self.assertEqual(self.names("sandwich", ()), [])
        # Two of the four matches are left, so the request is no longer unclear.
        self.assertEqual(self.names("jollof", [2, 3]), ["Beef jollof", "Jollof spaghetti"])

    def test_find_does_not_replace_an_unavailable_exact_dish(self):
        self.assertEqual(self.names("jollof rice", {1, 2, 3}), [])

    def test_find_refuses_availability_that_is_not_positions(self):
        for available in ([True, False], [len(MENU)], [-1], ["0"]):
            with self.subTest(available=available), self.assertRaises(ValueError):
                self.menu.find("water", available)


if __name__ == "__main__":
    unittest.main()
