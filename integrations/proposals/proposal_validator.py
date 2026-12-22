"""Strict validator for untrusted restaurant proposals.

Turns raw JSON text into one of two inert, typed values, or rejects it whole.
Nothing here performs a lookup, writes stock, opens a file or uses the network.
See README.md for the trust boundary.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, NoReturn, Union

__all__ = [
    "MenuLookup",
    "Proposal",
    "ProposalRejected",
    "RejectionCode",
    "StockCountDraft",
    "StockCountLine",
    "Unit",
    "parse_proposal",
]

SCHEMA_VERSION = 1
MAX_BYTES = 16_384
MAX_DEPTH = 3
MAX_TEXT_LENGTH = 80
MAX_TEXT_DIGITS = 6
MAX_LINES = 50


class RejectionCode(str, Enum):
    WRONG_INPUT_TYPE = "wrong_input_type"
    TOO_LARGE = "too_large"
    INVALID_ENCODING = "invalid_encoding"
    INVALID_JSON = "invalid_json"
    TOO_DEEP = "too_deep"
    DUPLICATE_KEY = "duplicate_key"
    NUMBER_NOT_ALLOWED = "number_not_allowed"
    WRONG_TYPE = "wrong_type"
    UNKNOWN_FIELD = "unknown_field"
    MISSING_FIELD = "missing_field"
    UNSUPPORTED_VERSION = "unsupported_version"
    UNKNOWN_KIND = "unknown_kind"
    INVALID_TEXT = "invalid_text"
    PRICE_NOT_ALLOWED = "price_not_allowed"
    INVALID_LINE_COUNT = "invalid_line_count"
    COUNT_NOT_ABSOLUTE = "count_not_absolute"
    INVALID_COUNT = "invalid_count"
    UNKNOWN_UNIT = "unknown_unit"
    FRACTIONAL_COUNT = "fractional_count"
    DUPLICATE_ITEM = "duplicate_item"


class ProposalRejected(Exception):
    """The proposal was rejected as a whole.

    ``path`` contains only schema names and list positions, never input text,
    so the exception is safe to log.
    """

    def __init__(self, code: RejectionCode, path: str = "$") -> None:
        super().__init__(f"{code.value} at {path}")
        self.code = code
        self.path = path


class Unit(str, Enum):
    PIECE = "piece"
    PORTION = "portion"
    BOTTLE = "bottle"
    CAN = "can"
    PACK = "pack"
    BAG = "bag"
    CARTON = "carton"
    CRATE = "crate"
    KILOGRAM = "kg"
    GRAM = "g"
    LITRE = "l"
    MILLILITRE = "ml"


_FRACTIONAL_UNITS = frozenset(
    {Unit.KILOGRAM, Unit.GRAM, Unit.LITRE, Unit.MILLILITRE}
)


@dataclass(frozen=True)
class MenuLookup:
    """Search text for a read-only menu lookup."""

    query: str


@dataclass(frozen=True)
class StockCountLine:
    """One claimed absolute count. ``item_name`` is a label, not an identifier."""

    item_name: str
    count: Decimal
    unit: Unit


@dataclass(frozen=True)
class StockCountDraft:
    """Unconfirmed counts for a person to review."""

    lines: tuple[StockCountLine, ...]


Proposal = Union[MenuLookup, StockCountDraft]

_COUNT = re.compile(r"(?:0|[1-9][0-9]{0,5})(?:\.[0-9]{1,3})?")
_DOTTED_DIGITS = re.compile(r"[0-9]\.[0-9]+\.")
# A currency word that is not part of a longer word; adjacent digits still match.
_CURRENCY = re.compile(
    r"(?<![^\W\d_])"
    r"(?:ghs|ghc|cedis?|pesewas?|usd|usdc|usdt|dollars?|eur|euros?|gbp|ngn|naira)"
    r"(?![^\W\d_])"
)
_PUNCTUATION = frozenset(" '\u2019-&(),%.")
# Tone and accent marks, needed where no precomposed letter exists.
_COMBINING = frozenset("\u0300\u0301\u0302\u0303\u0304\u0308\u030c")


def parse_proposal(raw: str | bytes) -> Proposal:
    """Validate raw JSON text and return an inert typed proposal.

    Raises ``ProposalRejected`` for anything outside the allowlist. Input is
    never repaired, trimmed or partly accepted. Pass the original text rather
    than a decoded object: decoding first hides duplicate keys.
    """
    data = _decode(_read_text(raw))
    if type(data) is not dict:
        _reject(RejectionCode.WRONG_TYPE)

    # The kind decides which fields are allowed, so it is read first.
    if "kind" not in data:
        _reject(RejectionCode.MISSING_FIELD, "$.kind")
    kind = _string(data["kind"], "$.kind")
    if kind == "menu_lookup":
        _exact_fields(data, ("version", "kind", "query"), "$")
        _version(data["version"])
        return MenuLookup(query=_text(data["query"], "$.query"))
    if kind == "stock_count_draft":
        _exact_fields(data, ("version", "kind", "lines"), "$")
        _version(data["version"])
        return StockCountDraft(lines=_lines(data["lines"]))
    _reject(RejectionCode.UNKNOWN_KIND, "$.kind")


def _reject(code: RejectionCode, path: str = "$") -> NoReturn:
    raise ProposalRejected(code, path)


def _read_text(raw: object) -> str:
    # Errors are raised outside ``except`` blocks throughout, so the input does
    # not survive in the exception context and reach an error reporter.
    if type(raw) is bytes:
        if len(raw) > MAX_BYTES:
            _reject(RejectionCode.TOO_LARGE)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            pass
        _reject(RejectionCode.INVALID_ENCODING)
    if type(raw) is not str:
        _reject(RejectionCode.WRONG_INPUT_TYPE)
    if len(raw) > MAX_BYTES:
        _reject(RejectionCode.TOO_LARGE)
    try:
        size = len(raw.encode("utf-8"))
    except UnicodeEncodeError:
        size = -1
    if size < 0:
        _reject(RejectionCode.INVALID_ENCODING)
    if size > MAX_BYTES:
        _reject(RejectionCode.TOO_LARGE)
    return raw


def _decode(text: str) -> Any:
    _check_depth(text)
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=_small_int,
            parse_float=_no_number,
            parse_constant=_no_number,
        )
    except (ValueError, RecursionError):
        pass
    _reject(RejectionCode.INVALID_JSON)


def _check_depth(text: str) -> None:
    """Bound nesting before the recursive decoder sees the text."""
    depth = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                _reject(RejectionCode.TOO_DEEP)
        elif char in "]}":
            depth -= 1


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        _reject(RejectionCode.DUPLICATE_KEY)
    return result


def _small_int(literal: str) -> int:
    # The schema version is the only number in the format.
    if len(literal) > 3:
        _reject(RejectionCode.NUMBER_NOT_ALLOWED)
    return int(literal)


def _no_number(_literal: str) -> NoReturn:
    _reject(RejectionCode.NUMBER_NOT_ALLOWED)


def _exact_fields(value: dict[str, Any], fields: tuple[str, ...], path: str) -> None:
    if value.keys() - set(fields):
        _reject(RejectionCode.UNKNOWN_FIELD, path)
    for field in fields:
        if field not in value:
            _reject(RejectionCode.MISSING_FIELD, f"{path}.{field}")


def _version(value: object) -> None:
    # ``True == 1`` in Python, so the exact type matters.
    if type(value) is not int:
        _reject(RejectionCode.WRONG_TYPE, "$.version")
    if value != SCHEMA_VERSION:
        _reject(RejectionCode.UNSUPPORTED_VERSION, "$.version")


def _string(value: object, path: str) -> str:
    if type(value) is not str:
        _reject(RejectionCode.WRONG_TYPE, path)
    return value


def _text(value: object, path: str) -> str:
    text = _string(value, path)
    if not _is_plain_name(text):
        _reject(RejectionCode.INVALID_TEXT, path)
    if _CURRENCY.search(text.casefold()):
        _reject(RejectionCode.PRICE_NOT_ALLOWED, path)
    return text


def _is_plain_name(text: str) -> bool:
    if not 1 <= len(text) <= MAX_TEXT_LENGTH:
        return False
    if not unicodedata.is_normalized("NFKC", text):
        return False
    # A leading symbol could become a formula in a spreadsheet export.
    if not (_is_digit(text[0]) or _is_latin_letter(text[0])):
        return False
    if text.endswith(" ") or "  " in text or _DOTTED_DIGITS.search(text):
        return False

    letters = digits = 0
    for index, char in enumerate(text):
        previous = text[index - 1] if index else ""
        following = text[index + 1] if index + 1 < len(text) else ""
        if _is_latin_letter(char):
            letters += 1
        elif _is_digit(char):
            digits += 1
        elif char in _COMBINING:
            if not _is_latin_letter(previous):
                return False
        elif char == ".":
            # "Dr. Pepper" and "1.5L" are names; "example.com" is a destination.
            decimal_point = _is_digit(previous) and _is_digit(following)
            if following != " " and not decimal_point:
                return False
        elif char not in _PUNCTUATION:
            return False
    return letters > 0 and digits <= MAX_TEXT_DIGITS


def _is_digit(char: str) -> bool:
    return char != "" and char in "0123456789"


def _is_latin_letter(char: str) -> bool:
    return char.isalpha() and unicodedata.name(char, "").startswith("LATIN ")


def _lines(value: object) -> tuple[StockCountLine, ...]:
    if type(value) is not list:
        _reject(RejectionCode.WRONG_TYPE, "$.lines")
    if not 1 <= len(value) <= MAX_LINES:
        _reject(RejectionCode.INVALID_LINE_COUNT, "$.lines")
    lines = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        path = f"$.lines[{index}]"
        line = _line(item, path)
        key = line.item_name.casefold().replace("\u2019", "'")
        if key in seen:
            _reject(RejectionCode.DUPLICATE_ITEM, f"{path}.item_name")
        seen.add(key)
        lines.append(line)
    return tuple(lines)


def _line(value: object, path: str) -> StockCountLine:
    if type(value) is not dict:
        _reject(RejectionCode.WRONG_TYPE, path)
    _exact_fields(value, ("item_name", "count_basis", "count", "unit"), path)
    item_name = _text(value["item_name"], f"{path}.item_name")

    if _string(value["count_basis"], f"{path}.count_basis") != "absolute":
        _reject(RejectionCode.COUNT_NOT_ABSOLUTE, f"{path}.count_basis")

    count_text = _string(value["count"], f"{path}.count")
    if not _COUNT.fullmatch(count_text):
        _reject(RejectionCode.INVALID_COUNT, f"{path}.count")

    unit_text = _string(value["unit"], f"{path}.unit")
    unit = next((unit for unit in Unit if unit.value == unit_text), None)
    if unit is None:
        _reject(RejectionCode.UNKNOWN_UNIT, f"{path}.unit")
    if "." in count_text and unit not in _FRACTIONAL_UNITS:
        _reject(RejectionCode.FRACTIONAL_COUNT, f"{path}.count")
    return StockCountLine(item_name, Decimal(count_text), unit)
