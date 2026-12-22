"""Self-contained examples. All names and counts are invented."""

import dataclasses
import json
import unittest
from decimal import Decimal

from .proposal_validator import (
    MAX_BYTES,
    MAX_LINES,
    MenuLookup,
    ProposalRejected,
    RejectionCode as Code,
    StockCountDraft,
    StockCountLine,
    Unit,
    parse_proposal,
)


def menu(**changes):
    return {"version": 1, "kind": "menu_lookup", "query": "jollof rice", **changes}


def line(**changes):
    return {
        "item_name": "Rice",
        "count_basis": "absolute",
        "count": "12.5",
        "unit": "kg",
        **changes,
    }


def stock(*lines, **changes):
    return {
        "version": 1,
        "kind": "stock_count_draft",
        "lines": list(lines),
        **changes,
    }


def without(value, field):
    return {key: item for key, item in value.items() if key != field}


class ProposalTestCase(unittest.TestCase):
    def assertRejected(self, value, code, path=None):
        raw = value if isinstance(value, (str, bytes)) else json.dumps(value)
        with self.assertRaises(ProposalRejected) as caught:
            parse_proposal(raw)
        self.assertEqual(caught.exception.code, code)
        if path is not None:
            self.assertEqual(caught.exception.path, path)
        return caught.exception


class AcceptedTests(ProposalTestCase):
    def test_menu_lookup(self):
        for encode in (str, str.encode):
            self.assertEqual(
                parse_proposal(encode(json.dumps(menu()))), MenuLookup("jollof rice")
            )

    def test_stock_count_draft(self):
        proposal = stock(line(), line(item_name="Eggs", count="0", unit="piece"))
        self.assertEqual(
            parse_proposal(json.dumps(proposal)),
            StockCountDraft(
                (
                    StockCountLine("Rice", Decimal("12.5"), Unit.KILOGRAM),
                    StockCountLine("Eggs", Decimal("0"), Unit.PIECE),
                )
            ),
        )

    def test_realistic_names(self):
        for name in (
            "7Up 500ml",
            "Dr. Pepper",
            "Water 1.5L",
            "Auntie\u2019s waakye",
            "Fish & chips (large)",
            "Milk 2%",
            "Nkat\u025bnkwan",
            "K\u0254\u0301k\u0254\u0301",
            "Euroshopper beans",
        ):
            with self.subTest(name=name):
                result = parse_proposal(json.dumps(menu(query=name)))
                self.assertEqual(result.query, name)

    def test_results_are_immutable(self):
        result = parse_proposal(json.dumps(stock(line())))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.lines = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.lines[0].count = Decimal("1")


class EnvelopeTests(ProposalTestCase):
    def test_input_must_be_exactly_one_json_document(self):
        valid = json.dumps(menu())
        for raw in (
            "",
            "Here you go: " + valid,
            f"```json\n{valid}\n```",
            valid + valid,
            valid + " extra",
            "\ufeff" + valid,
            valid[:-1],
            "{'kind': 'menu_lookup'}",
            "]" * 10 + valid,
        ):
            with self.subTest(raw=raw):
                self.assertRejected(raw, Code.INVALID_JSON)

    def test_decoded_objects_are_not_accepted(self):
        for raw in (menu(), None, bytearray(b"{}")):
            with self.assertRaises(ProposalRejected) as caught:
                parse_proposal(raw)
            self.assertEqual(caught.exception.code, Code.WRONG_INPUT_TYPE)

    def test_encoding(self):
        self.assertRejected(b"\xff\xfe", Code.INVALID_ENCODING)
        self.assertRejected('"\ud800"', Code.INVALID_ENCODING)
        self.assertRejected(menu(query="rice\ud800"), Code.INVALID_TEXT)

    def test_size_is_measured_in_bytes(self):
        valid = json.dumps(menu())
        parse_proposal(valid.ljust(MAX_BYTES))
        self.assertRejected(valid.ljust(MAX_BYTES + 1), Code.TOO_LARGE)
        self.assertRejected(valid.encode().ljust(MAX_BYTES + 1), Code.TOO_LARGE)
        self.assertRejected('"' + "\u0254" * (MAX_BYTES // 2) + '"', Code.TOO_LARGE)

    def test_nesting(self):
        self.assertRejected("[" * MAX_BYTES, Code.TOO_DEEP)
        self.assertRejected(menu(query=[[["x"]]]), Code.TOO_DEEP)
        # Brackets inside a string are text, including after an escaped quote.
        self.assertRejected(menu(query='"[[[[{{{{'), Code.INVALID_TEXT)

    def test_duplicate_keys(self):
        self.assertRejected(
            '{"version":1,"kind":"menu_lookup","query":"a","query":"b"}',
            Code.DUPLICATE_KEY,
        )
        self.assertRejected(
            json.dumps(stock(line())).replace(
                '"count": "12.5"', '"count": "12.5", "c\\u006funt": "99"'
            ),
            Code.DUPLICATE_KEY,
        )

    def test_numbers(self):
        for number in ("NaN", "Infinity", "-Infinity", "1.0", "1e0", "9" * 9000):
            with self.subTest(number=number[:10]):
                self.assertRejected(
                    json.dumps(menu()).replace("1", number, 1),
                    Code.NUMBER_NOT_ALLOWED,
                )

    def test_top_level_type(self):
        for raw in ("[]", "null", '"text"', "1"):
            self.assertRejected(raw, Code.WRONG_TYPE, "$")

    def test_version(self):
        self.assertRejected(menu(version=2), Code.UNSUPPORTED_VERSION)
        for version in (True, "1", None):
            self.assertRejected(menu(version=version), Code.WRONG_TYPE, "$.version")

    def test_kind(self):
        for kind in ("payment", "Menu_Lookup", "menu_lookup ", "__class__", ""):
            self.assertRejected(menu(kind=kind), Code.UNKNOWN_KIND)
        for kind in (None, ["menu_lookup"], {}):
            self.assertRejected(menu(kind=kind), Code.WRONG_TYPE, "$.kind")


class AuthorityTests(ProposalTestCase):
    FORBIDDEN = (
        "price",
        "currency",
        "permissions",
        "role",
        "url",
        "callback",
        "id",
        "item_id",
        "restaurant_id",
        "confirmed",
        "confirmation",
        "payment",
        "quantity",
        "delta",
        "command",
        "Query",
        "__proto__",
    )

    def test_extra_fields_are_rejected_at_every_level(self):
        for field in self.FORBIDDEN:
            with self.subTest(field=field):
                extra = {field: "x"}
                self.assertRejected(menu(**extra), Code.UNKNOWN_FIELD, "$")
                self.assertRejected(stock(line(), **extra), Code.UNKNOWN_FIELD, "$")
                self.assertRejected(
                    stock(line(**extra)), Code.UNKNOWN_FIELD, "$.lines[0]"
                )

    def test_kinds_do_not_share_fields(self):
        self.assertRejected(menu(lines=[line()]), Code.UNKNOWN_FIELD)
        self.assertRejected(stock(line(), query="rice"), Code.UNKNOWN_FIELD)

    def test_required_fields(self):
        for field in ("version", "kind", "query"):
            self.assertRejected(
                without(menu(), field), Code.MISSING_FIELD, f"$.{field}"
            )
        self.assertRejected(without(stock(), "lines"), Code.MISSING_FIELD, "$.lines")
        for field in line():
            self.assertRejected(
                stock(without(line(), field)),
                Code.MISSING_FIELD,
                f"$.lines[0].{field}",
            )

    def test_rejection_does_not_echo_input(self):
        marker = "SENSITIVE"
        for raw in (
            json.dumps(menu(**{marker: 1})),
            json.dumps(menu(query=marker + "\n")),
            json.dumps(menu(kind=marker)),
            '{"query": ' + marker,
            marker.encode() + b"\xff",
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ProposalRejected) as caught:
                    parse_proposal(raw)
                error = caught.exception
                self.assertNotIn(marker, str(error))
                self.assertIsNone(error.__cause__)
                self.assertIsNone(error.__context__)


class TextTests(ProposalTestCase):
    def test_unsafe_text(self):
        for text in (
            "",
            " ",
            " rice",
            "rice ",
            "fried  rice",
            "rice\nbeans",
            "rice\x00",
            "rice\u200b",
            "rice\u202egnp",
            "rice\u00a0beans",
            "r\u0456ce",  # Cyrillic lookalike
            "\uff52ice",  # fullwidth letter
            "cafe\u0301",  # not normalised
            "\u0301rice",
            "https://example.com",
            "example.com",
            "example\u3002com",
            "10.0.0.1 rice",
            "user@example",
            "../rice",
            "=SUM(A1)",
            "-rice",
            "$(id)",
            "rice; ls",
            "<b>rice</b>",
            "${rice}",
            "rice \u20b550",
            "rice $5",
            "12",
            "call 0000000000",
            "00000000-0000-0000-0000-00000000000a",
            "x" * 81,
        ):
            with self.subTest(text=text):
                self.assertRejected(menu(query=text), Code.INVALID_TEXT, "$.query")
                self.assertRejected(
                    stock(line(item_name=text)),
                    Code.INVALID_TEXT,
                    "$.lines[0].item_name",
                )

    def test_currency_words(self):
        for text in ("Rice GHS 50", "Rice 50ghs", "Rice (5 cedis)", "Rice USDC"):
            with self.subTest(text=text):
                self.assertRejected(menu(query=text), Code.PRICE_NOT_ALLOWED)

    def test_wrong_types(self):
        for value in (None, 1, True, ["rice"], {"$ne": ""}):
            self.assertRejected(menu(query=value), Code.WRONG_TYPE, "$.query")


class StockTests(ProposalTestCase):
    def test_line_limits(self):
        self.assertRejected(stock(), Code.INVALID_LINE_COUNT)
        names = [f"Item {number}" for number in range(MAX_LINES + 1)]
        lines = [line(item_name=name) for name in names]
        self.assertEqual(
            len(parse_proposal(json.dumps(stock(*lines[:-1]))).lines), MAX_LINES
        )
        self.assertRejected(stock(*lines), Code.INVALID_LINE_COUNT)

    def test_container_types(self):
        for lines in (None, {}, "rice"):
            self.assertRejected(stock(lines=lines), Code.WRONG_TYPE, "$.lines")
        self.assertRejected(stock("rice"), Code.WRONG_TYPE, "$.lines[0]")

    def test_only_absolute_counts(self):
        for basis in ("delta", "relative", "estimated", "Absolute", ""):
            self.assertRejected(
                stock(line(count_basis=basis)), Code.COUNT_NOT_ABSOLUTE
            )
        self.assertRejected(stock(line(count_basis=True)), Code.WRONG_TYPE)

    def test_count_format(self):
        for count in (
            "",
            "+5",
            "-5",
            "-0",
            "05",
            ".5",
            "5.",
            "1e3",
            "1,000",
            "1_000",
            "0x10",
            " 5",
            "5\n",
            "NaN",
            "Infinity",
            "about 5",
            "5 kg",
            "2+3",
            "\u0665",
            "1000000",
            "1.0001",
        ):
            with self.subTest(count=count):
                self.assertRejected(stock(line(count=count)), Code.INVALID_COUNT)

    def test_count_type(self):
        for count in (None, 5, True):
            self.assertRejected(
                stock(line(count=count)), Code.WRONG_TYPE, "$.lines[0].count"
            )
        self.assertRejected(stock(line(count=5.5)), Code.NUMBER_NOT_ALLOWED)
        self.assertRejected(stock(line(count=["5"])), Code.TOO_DEEP)

    def test_units(self):
        for unit in ("KG", "kilos", "", "Unit.KILOGRAM"):
            self.assertRejected(stock(line(unit=unit)), Code.UNKNOWN_UNIT)
        self.assertRejected(stock(line(unit=None)), Code.WRONG_TYPE)
        self.assertRejected(stock(line(unit="piece")), Code.FRACTIONAL_COUNT)

    def test_duplicate_items(self):
        self.assertRejected(
            stock(line(), line(item_name="RICE", count="3", unit="bag")),
            Code.DUPLICATE_ITEM,
            "$.lines[1].item_name",
        )

    def test_one_bad_line_rejects_the_draft(self):
        self.assertRejected(
            stock(line(), line(item_name="Beans", count="-1")),
            Code.INVALID_COUNT,
            "$.lines[1].count",
        )


if __name__ == "__main__":
    unittest.main()
