"""
Turns a natural-language question into a structured query over the scene graph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

from src.core.labels import COCO_SUPERCATEGORIES, SYNONYMS, base_label

# (pattern, predicates that satisfy it), most specific first.
PREDICATE_PATTERNS: List[Tuple[str, FrozenSet[str]]] = [(p, frozenset(s)) for p, s in [
    (r"in front of", {"in_front_of"}),
    (r"(?:to the |on the )?left(?: side)? of", {"left_of"}),
    (r"(?:to the |on the )?right(?: side)? of", {"right_of"}),
    (r"next to|near(?:by)?|beside|close to|adjacent to|by the side of", {"near"}),
    (r"sit(?:ting|s)?(?: down)?(?: on| in| at)?", {"sitting_on"}),
    (r"stand(?:ing|s)?(?: on| in)?", {"standing_on"}),
    (r"rid(?:ing|e|es)|driving", {"riding"}),
    (r"hold(?:ing|s)?|carry(?:ing)?|carries", {"holding"}),
    (r"wear(?:ing|s)?", {"wearing"}),
    (r"using", {"using"}),
    (r"look(?:ing|s)? at|watch(?:ing|es)?", {"looking_at"}),
    (r"overlap(?:ping|s)?(?: with)?|touching", {"overlapping", "on", "sitting_on", "riding", "holding"}),
    (r"behind", {"behind"}),
    (r"under(?:neath)?|below|beneath", {"under"}),
    (r"above|over", {"above", "on"}),
    (r"inside(?: of)?|within", {"inside"}),
    (r"on top of|on", {"on", "sitting_on", "standing_on", "riding"}),
    (r"in", {"inside", "sitting_on"}),
]]

KNOWLEDGE_PATTERNS: List[Tuple[str, FrozenSet[str]]] = [(p, frozenset(s)) for p, s in [
    (r"used for|use of|purpose of|\bfor\?*$", {"UsedFor"}),
    (r"\bwhat can\b|capable of|able to", {"CapableOf", "UsedFor"}),
    (r"made of|made from|material", {"MadeOf"}),
    (r"kind of|type of|category", {"IsA"}),
    (r"propert(?:y|ies)|what .* like", {"HasProperty"}),
]]

EVENT_PATTERNS: List[Tuple[str, FrozenSet[str]]] = [(p, frozenset(s)) for p, s in [
    (r"\bdisappear(?:ed|s)?\b|\bleave\b|\bleft the (?:scene|frame|video)\b|\bgone\b", {"disappeared"}),
    (r"\bappear(?:ed|s)?\b|\benter(?:ed|s)?\b|\bshow(?:ed)? up\b|\barrive[ds]?\b", {"appeared", "visible"}),
    (r"\bmov(?:e|ed|es|ing)\b", {"moved"}),
    (r"\bhappen(?:ed|s|ing)?\b|\bchang(?:e|ed|es)\b|\bevents?\b|\btimeline\b",
     {"appeared", "visible", "disappeared", "moved", "relation_changed"}),
]]


@dataclass
class Mention:
    """An object, or class of objects, named in the question."""

    text: str
    nodes: List[str]  # matching scene nodes; empty when the thing is not in the scene
    span: Tuple[int, int]


@dataclass
class Query:
    kind: str  # existence | count | location | check | find | activity | why | knowledge | events | overview | unknown
    mentions: List[Mention] = field(default_factory=list)
    predicates: FrozenSet[str] = frozenset()
    phrase: str = ""  # the words that expressed the predicate
    subject_first: bool = False  # the first object comes before the predicate: "what is the cat sitting on"
    unknown_object: bool = False  # something was named that the scene vocabulary does not know


def _plurals(word: str) -> List[str]:
    if word == "person":
        return ["people", "persons"]
    if word.endswith("y") and word[-2] not in "aeiou":
        return [word[:-1] + "ies"]
    if word.endswith("fe"):
        return [word[:-2] + "ves"]
    if word.endswith(("s", "x", "ch", "sh")):
        return [word + "es"]
    return [word + "s"]


class GraphQueryParser:
    """``nodes`` are the scene's object names, ``categories`` maps a category to its nodes."""

    def __init__(self, nodes: Iterable[str], categories: Optional[Dict[str, List[str]]] = None):
        self.nodes = list(nodes)
        self.lexicon: Dict[str, List[str]] = {}
        known = {label for group in COCO_SUPERCATEGORIES.values() for label in group}
        for label in known | {base_label(n).lower() for n in self.nodes}:
            matching = [n for n in self.nodes if base_label(n).lower() == label]
            for word in [label, *SYNONYMS.get(label, [])]:
                for form in [word, *_plurals(word)]:
                    self.lexicon.setdefault(form, []).extend(n for n in matching if n not in
                                                             self.lexicon.get(form, []))
        for category, members in (categories or {}).items():
            for form in [category, *_plurals(category)]:
                self.lexicon.setdefault(form, list(members))
        words = sorted(self.lexicon, key=len, reverse=True)
        self._pattern = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b(?:[ _](\d+))?")

    def _mentions(self, text: str) -> List[Mention]:
        found = []
        for m in self._pattern.finditer(text):
            nodes = self.lexicon[m.group(1)]
            if m.group(2):
                nodes = [n for n in nodes if n.endswith(f"_{m.group(2)}")]
            found.append(Mention(m.group(0), nodes, m.span()))
        return found

    def parse(self, question: str) -> Query:
        text = re.sub(r"[^\w\s]", " ", question.lower())
        text = re.sub(r"\s+", " ", text).strip()
        mentions = self._mentions(text)

        # Look for a predicate outside the object names, so "on" never comes from "person".
        masked = text
        for m in mentions:
            masked = masked[:m.span[0]] + "#" * (m.span[1] - m.span[0]) + masked[m.span[1]:]
        relational = re.sub(r"\bin (?:the |this )?(?:scene|image|picture|photo|video|frame|view)\b",
                            lambda m: " " * len(m.group(0)), masked)
        predicates, phrase, subject_first = frozenset(), "", False
        for pattern, names in PREDICATE_PATTERNS:
            hit = re.search(rf"\b(?:{pattern})\b", relational)
            if hit:
                predicates, phrase = names, hit.group(0)
                subject_first = bool(mentions) and mentions[0].span[0] < hit.start()
                break

        def query(kind: str, preds=predicates) -> Query:
            return Query(kind, mentions, preds, phrase, subject_first)

        if re.match(r"why\b", text):
            return query("why")
        for pattern, names in EVENT_PATTERNS:
            if re.search(pattern, relational) and not (names == {"disappeared"} and predicates):
                return query("events", names)
        if mentions and re.fullmatch(r"(?:what|who) (?:is|are) (?:an? |the |this )?#+", masked):
            return query("knowledge", frozenset({"IsA"}))
        if mentions and re.match(r"(?:what|which)\b", text):
            for pattern, names in KNOWLEDGE_PATTERNS:
                if re.search(pattern, masked):
                    return query("knowledge", names)
        if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", text):
            return query("count")
        if re.match(r"where\b", text):
            return query("location")
        if re.match(r"(?:what|who|which)\b", text):
            if predicates and mentions:
                return query("find")
            if mentions and re.search(r"\bdoing\b", text):
                return query("activity")
            if not mentions and re.search(r"\bsee\b|\bthere\b|\bobjects?\b|\bscene\b|\bvisible\b|\bimage\b|\bvideo\b", text):
                return query("overview")
            if mentions and not predicates and re.search(r"\bsee\b|\bthere\b|\bvisible\b", text):
                return query("existence")
            return query("unknown")
        if re.match(r"describe\b", text):
            return query("overview")
        if re.match(r"(?:is|are|was|were|does|do|did|can|has|have)\b", text):
            if predicates and len(mentions) >= 2:
                return query("check")
            if predicates and mentions:
                rest = relational[relational.index(phrase) + len(phrase):]
                named = re.search(r"\b(?:a|an|the|any)\s+[a-z]+", rest)
                result = query("check")
                result.unknown_object = bool(named)
                return result
            if mentions:
                return query("existence")
        return query("unknown")
