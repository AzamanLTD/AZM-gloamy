"""Word rules that decide which dishes a request may refer to.

The rules can only narrow the menu. They work on published names, so they cannot
establish ingredients, dietary safety, price or stock. Every word of a request
must be accounted for; an unexplained word means no match, never a near match.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Collection, Sequence

# More matches than this means the request does not identify a dish.
MAX_MATCHES = 3
# A shorter word is too close to other food words to correct.
_MIN_CORRECTED = 5

# "Low carb", "lower-carbohydrate", "low in carbs", "lowcarb". Written once, so a
# dish name and a request are always read in the same way.
_REDUCED = (r"(?:zero|0|low(?:er|est)?|reduced|less|fewer|light|lite|half) ?(?:(?:in|net) )?"
            r"(?:carb(?:ohydrate)?s?|sugars?|fats?|cal(?:orie)?s?|salt|sodium|alcohol|"
            r"gluten|lactose|dairy|cholesterol|caffeine)")
_NEGATION = (r"no|not|non|never|without|sans|minus|except|free|\w+free|"
             r"(?!(?:bone|skin|seed)less\b)\w*less|" + _REDUCED)
_NEGATED = re.compile(
    rf"\b(?:{_NEGATION}|hold|omit(?:s|ted)?|removed|mock|imitation|faux)\b")
# Incomplete on purpose: the unexplained-word rule covers the rest, so a word
# matters here only if a published name could contain it.
_RESTRICTED = re.compile(
    rf"\b(?:{_NEGATION}|avoid|exclud\w+|dont|cant|cannot|allerg\w*|intoleran\w*|"
    r"lactose|co?eliacs?|diabetics?|pregnan\w*|vegans?|vegetarians?|veggies?|"
    r"pescatarians?|plant based|halal|kosher|keto|healthy|safe|contains?)\b")
_REQUEST = re.compile(
    r"(?:(?:please|hello|hi) )?(?:"
    r"(?:(?:i|we) (?:want|need|would like)|(?:id|wed) like)(?: to (?:order|have|get|try))?|"
    r"(?:ill|well) (?:have|take)|have you got|(?:im|i am|we are) after|"
    r"(?:can|could|may) (?:i|we) (?:have|get)|do you (?:have|sell|serve)|"
    r"(?:is|are) there|(?:(?:im|i am|we are) )?looking for|"
    r"(?:give|show|get) me|let me (?:have|get))\b")
_CONNECTING = frozenset(
    {"a", "an", "the", "with", "from", "and", "n", "of", "some", "any", "please"})
# On their own these describe many things and name no dish.
_VAGUE = frozenset({"hot", "cold", "warm", "fresh", "sweet", "big", "small", "large",
                    "milk", "new", "best", "good", "nice", "special", "day"})


def _plain(text: str) -> str:
    """Lower-case words without accents, apostrophes or punctuation."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c) and c not in "'\u2019")
    return " ".join(re.findall(r"\w+", text))


def _singular(word: str) -> str:
    """Fold regular English plurals. Applied to both sides, so it need not be a word."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ie"):
        return word[:-2] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "oes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _words(plain: str) -> frozenset[str]:
    return frozenset(_singular(w) for w in plain.split()) - _CONNECTING


def _one_slip(typed: str, word: str) -> bool:
    """One letter missing, doubled or swapped with its neighbour.

    Any other added letter, a replaced letter or a changed end often gives a
    different word: waiter and water, roast and toast, cream and creamy.
    """
    if typed[0] != word[0] or typed[-1] != word[-1]:
        return False
    if len(typed) == len(word):
        diff = [i for i in range(len(word)) if typed[i] != word[i]]
        return (len(diff) == 2 and diff[1] == diff[0] + 1
                and typed[diff[0]] == word[diff[1]] and typed[diff[1]] == word[diff[0]])
    if len(typed) + 1 == len(word):
        return any(word[:i] + word[i + 1:] == typed for i in range(len(word)))
    return len(typed) == len(word) + 1 and any(
        typed[i] == typed[i + 1] and typed[:i] + typed[i + 1:] == word
        for i in range(len(word)))


class MenuWords:
    """The words of one published menu, and the dishes a request may refer to."""

    def __init__(self, names: Sequence[str]):
        plain = [_plain(name) for name in names]
        # "Rice without egg" must not answer "egg rice". Restrictions in a request
        # are declined anyway, so such a dish is left to ordinary search.
        self._dishes = [frozenset() if _NEGATED.search(p) else _words(p) for p in plain]
        self._known = frozenset().union(*self._dishes)
        self._targets = [w for w in self._known
                         if len(w) >= _MIN_CORRECTED and not _RESTRICTED.search(w)]

    def _corrected(self, word: str) -> str:
        if word in self._known or len(word) < _MIN_CORRECTED:
            return word
        near = [w for w in self._targets if _one_slip(word, w)]
        return near[0] if len(near) == 1 else word

    def find(self, query: str, available: Collection[int] | None = None
             ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Positions of dishes with exactly the requested words, and with more words.

        Both are empty if the request is restricted, unclear or not on the menu.
        Only positions in available are returned; None means that it is unknown.
        """
        positions = range(len(self._dishes))
        if available is not None:
            # A list of flags would otherwise be read as positions 0 and 1.
            if any(type(i) is not int or i not in positions for i in available):
                raise ValueError("Expected positions in this menu")
            available = frozenset(available)
        plain = _plain(query)
        if _RESTRICTED.search(plain):
            return (), ()
        request = _REQUEST.match(plain)
        words = {self._corrected(w) for w in _words(plain[request.end():] if request else plain)}
        if not words:
            return (), ()
        exact = tuple(i for i in positions if self._dishes[i] == words)
        wider = tuple(i for i in positions if self._dishes[i] > words and not words <= _VAGUE)
        if available is not None:
            # A named dish that is unavailable is not replaced by a similar one.
            if exact and available.isdisjoint(exact):
                return (), ()
            exact = tuple(i for i in exact if i in available)
            wider = tuple(i for i in wider if i in available)
        if len(exact) + len(wider) > MAX_MATCHES:
            wider = ()
        return (exact if len(exact) <= MAX_MATCHES else ()), wider
