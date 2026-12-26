"""
Deterministic question answering over an enriched scene graph.

Needs neither Neo4j nor an LLM. Every answer is backed by the exact facts it used.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional

from src.core.labels import ACTION_PREDICATES, SUPERCATEGORY_OF, base_label, display
from .graph_query_parser import GraphQueryParser, Mention, Query

INVERSE = {"left_of": "right_of", "right_of": "left_of", "inside": "contains", "contains": "inside",
           "near": "near", "overlapping": "overlapping", "behind": "in_front_of", "in_front_of": "behind"}

# Which relation describes a place best.
LOCATION_ORDER = ["sitting_on", "riding", "standing_on", "inside", "on", "under", "above", "behind",
                  "in_front_of", "left_of", "right_of", "near", "overlapping"]

PHRASES = {
    "on": "on", "under": "under", "above": "above", "inside": "inside", "contains": "around",
    "left_of": "to the left of", "right_of": "to the right of", "near": "near", "behind": "behind",
    "in_front_of": "in front of", "overlapping": "overlapping with", "holding": "holding", "riding": "riding",
    "sitting_on": "sitting on", "standing_on": "standing on", "wearing": "wearing", "using": "using",
    "looking_at": "looking at",
}
KNOWLEDGE_PHRASES = {"UsedFor": "is used for", "CapableOf": "can", "IsA": "is a kind of",
                     "MadeOf": "is made of", "HasProperty": "is typically"}
CAUSAL = ("MotivatedBy", "HasIntent", "Causes", "Wants", "Requires", "Prerequisite", "HasSubevent")


@dataclass
class SymbolicAnswer:
    answer: str
    facts: List[Dict[str, Any]] = field(default_factory=list)


def join(items: Iterable[str], word: str = "and") -> str:
    items = list(dict.fromkeys(items))
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} {word} {items[-1]}"


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:] + "."


class SymbolicReasoner:
    def __init__(self, triplets: List[Dict[str, Any]], events: Optional[List[Dict[str, Any]]] = None):
        self.events = events or []
        self.scene = [t for t in triplets if not t.get("inferred")]
        self.knowledge = [t for t in triplets if t.get("inferred")]
        self.objects: Dict[str, Dict[str, Any]] = {}
        for t in self.scene:
            for name in (t["subject"], t["object"]):
                if name != "scene":
                    self.objects.setdefault(name, {"subject": name, "predicate": "exists_in", "object": "scene",
                                                   "confidence": t["confidence"]})

        categories: Dict[str, List[str]] = defaultdict(list)
        for name in self.objects:
            category = SUPERCATEGORY_OF.get(base_label(name))
            if category:
                categories[category].append(name)
        for t in self.knowledge:
            if t["predicate"] == "IsA" and t["subject"] in self.objects:
                if t["subject"] not in categories[t["object"]]:
                    categories[t["object"]].append(t["subject"])
        self.parser = GraphQueryParser(self.objects, categories)

    def _relations(self, subjects: Optional[List[str]], predicates: Optional[FrozenSet[str]],
                   objects: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Scene facts read as subject-predicate-object, also using inverses (A left_of B = B right_of A)."""
        found: Dict[tuple, Dict[str, Any]] = {}
        for t in self.scene:
            readings = [(t["subject"], t["predicate"], t["object"])]
            if t["predicate"] in INVERSE:
                readings.append((t["object"], INVERSE[t["predicate"]], t["subject"]))
            for s, p, o in readings:
                if "scene" in (s, o) or p == "exists_in":
                    continue
                if (subjects is None or s in subjects) and (objects is None or o in objects) \
                        and (predicates is None or p in predicates):
                    fact = {**t, "subject": s, "predicate": p, "object": o}
                    if (s, p, o) not in found or fact["confidence"] > found[(s, p, o)]["confidence"]:
                        found[(s, p, o)] = fact
        return sorted(found.values(), key=lambda f: -f["confidence"])

    def _about(self, names: Iterable[str], predicates: Iterable[str]) -> List[Dict[str, Any]]:
        names, predicates = set(names), set(predicates)
        return [t for t in self.knowledge if t["subject"] in names and t["predicate"] in predicates]

    def _name(self, node: str) -> str:
        """Spoken name; the number is only needed when there are several of a kind."""
        alone = sum(base_label(n) == base_label(node) for n in self.objects) == 1
        return base_label(node) if alone else display(node)

    def _a(self, node: str) -> str:
        label = base_label(node)
        return f"{'an' if label[0] in 'aeiou' else 'a'} {label}"

    def _the(self, node: str) -> str:
        name = self._name(node)
        return f"the {name}" if name == base_label(node) else name  # "the dog", but "person 2"

    def _event_text(self, event: Dict[str, Any]) -> str:
        text = event["text"]
        for node in event["entities"]:
            text = text.replace(node, self._the(node))
        return text.replace("_", " ")

    def _say(self, fact: Dict[str, Any]) -> str:
        return f"{self._the(fact['subject'])} is {PHRASES[fact['predicate']]} {self._the(fact['object'])}"

    def answer(self, question: str) -> Optional[SymbolicAnswer]:
        """None when the question is not understood."""
        query = self.parser.parse(question)
        if query.kind == "unknown":
            return None
        if query.kind not in ("existence", "count", "overview", "events"):
            missing = [m for m in query.mentions if not m.nodes]
            if missing:
                return SymbolicAnswer(f"I can't see any {missing[0].text} in the scene.")
        return getattr(self, f"_{query.kind}")(query)

    def _overview(self, _: Query) -> SymbolicAnswer:
        if not self.objects:
            return SymbolicAnswer("I can't see any objects in the scene.")
        counts: Dict[str, int] = defaultdict(int)
        for name in self.objects:
            counts[base_label(name)] += 1
        listing = join(f"{n} {label}{'s' if n > 1 else ''}" for label, n in counts.items())
        best = [f for f in self._relations(None, ACTION_PREDICATES | {"on", "inside"}) if f["predicate"] in PHRASES][:3]
        extra = " " + sentence(join(self._say(f) for f in best)) if best else ""
        return SymbolicAnswer(f"I can see {listing}.{extra}", best)

    def _existence(self, query: Query) -> SymbolicAnswer:
        mention = query.mentions[0]
        if not mention.nodes:
            return SymbolicAnswer(f"No, I can't see any {mention.text} in the scene.")
        names = join(self._the(n) for n in mention.nodes)
        if len(query.mentions) > 1 and any(not m.nodes for m in query.mentions):
            absent = next(m for m in query.mentions if not m.nodes)
            return SymbolicAnswer(f"I can see {names}, but no {absent.text}.",
                                  [self.objects[n] for n in mention.nodes])
        kinds = self._about(mention.nodes, ["IsA"]) if base_label(mention.nodes[0]) not in mention.text else []
        return SymbolicAnswer(f"Yes, I can see {names}.", [self.objects[n] for n in mention.nodes] + kinds[:3])

    def _count(self, query: Query) -> Optional[SymbolicAnswer]:
        if not query.mentions:
            n = len(self.objects)
            return SymbolicAnswer(f"I can see {n} object{'s' if n != 1 else ''}.",
                                  list(self.objects.values()))
        mention, names = query.mentions[0], query.mentions[0].nodes
        facts = [self.objects[n] for n in names]
        if query.predicates and len(query.mentions) > 1:
            facts = self._relations(names, query.predicates, query.mentions[1].nodes)
            names = list(dict.fromkeys(f["subject"] for f in facts))
            return SymbolicAnswer(f"I count {len(names)} {mention.text} {query.phrase} the "
                                  f"{query.mentions[1].text}.", facts)
        listed = f": {join(self._the(n) for n in names)}" if names else ""
        return SymbolicAnswer(f"I count {len(names)} {mention.text}{listed}.", facts)

    def _location(self, query: Query) -> Optional[SymbolicAnswer]:
        if not query.mentions:
            return None
        lines, facts = [], []
        for name in query.mentions[0].nodes:
            options = self._relations([name], query.predicates or frozenset(LOCATION_ORDER))
            if not options and query.predicates:
                options = self._relations([name], frozenset(LOCATION_ORDER))
            options = [f for f in options if f["predicate"] in LOCATION_ORDER]
            if options:
                close = {f["object"] for f in self._relations([name], frozenset(["near"]))}

                def usefulness(f):
                    order = LOCATION_ORDER.index(f["predicate"])
                    direct = order <= LOCATION_ORDER.index("on")
                    # Without direct contact, a nearby landmark says more than a distant one.
                    return (0 if direct else 1, order if direct else f["object"] not in close,
                            order, -f["confidence"])

                best = min(options, key=usefulness)
                facts.append(best)
                lines.append(self._say(best))
        if not lines:
            return SymbolicAnswer(f"I can see the {query.mentions[0].text}, but nothing else to place it against.",
                                  [self.objects[n] for n in query.mentions[0].nodes])
        return SymbolicAnswer(sentence(join(lines)), facts)

    def _check(self, query: Query) -> SymbolicAnswer:
        subject = query.mentions[0]
        if len(query.mentions) < 2:
            if query.unknown_object:
                return SymbolicAnswer("I don't recognise one of the things you named, so I can't check that.")
            facts = self._relations(subject.nodes, query.predicates)
            if facts:
                return SymbolicAnswer(f"Yes, {self._say(facts[0])}.", facts[:3])
            return SymbolicAnswer(f"I don't see the {subject.text} {query.phrase} anything.")
        target = query.mentions[1]
        facts = self._relations(subject.nodes, query.predicates, target.nodes)
        if facts:
            return SymbolicAnswer(f"Yes, {self._say(facts[0])}.", facts[:3])
        actual = [f for f in self._relations(subject.nodes, None, target.nodes) if f["predicate"] in PHRASES]
        if actual:
            return SymbolicAnswer(f"I don't see that. {sentence(self._say(actual[0]))}", actual[:3])
        return SymbolicAnswer(f"No, I don't see the {subject.text} {query.phrase} the {target.text}.")

    def _find(self, query: Query) -> SymbolicAnswer:
        known: Mention = query.mentions[0]
        # "What is the cat sitting on?" names the subject; "Who is on the chair?" names the object.
        subject_first = query.subject_first
        if len(query.mentions) > 1:
            facts = self._relations(query.mentions[0].nodes, query.predicates, query.mentions[1].nodes)
        elif subject_first:
            facts = self._relations(known.nodes, query.predicates)
        else:
            facts = self._relations(None, query.predicates, known.nodes)
        if facts:
            return SymbolicAnswer(sentence(join(self._say(f) for f in facts[:4])), facts[:4])
        relation = f"the {known.text} {query.phrase} anything" if subject_first \
            else f"anything {query.phrase} the {known.text}"
        return SymbolicAnswer(f"I don't see {relation}.")

    def _activity(self, query: Query) -> SymbolicAnswer:
        nodes = query.mentions[0].nodes
        facts = self._relations(nodes, ACTION_PREDICATES)
        if facts:
            return SymbolicAnswer(sentence(join(self._say(f) for f in facts[:3])), facts[:3])
        moves = [e for e in self.events if e["type"] == "moved" and set(e["entities"]) & set(nodes)]
        if moves:
            return SymbolicAnswer(sentence(join(self._event_text(e) for e in moves[:3])), moves[:3])
        place = self._location(Query("location", query.mentions))
        return SymbolicAnswer("I don't see a specific action. " + place.answer, place.facts)

    def _why(self, query: Query) -> Optional[SymbolicAnswer]:
        nodes = query.mentions[0].nodes if query.mentions else None
        actions = [f for f in self._relations(nodes, query.predicates or ACTION_PREDICATES)
                   if f["predicate"] in ACTION_PREDICATES]
        if not actions:
            return None
        action = actions[0]
        causes = self._about([action["predicate"]], CAUSAL)
        uses = self._about([action["object"]], ["UsedFor"])
        if not causes and not uses:
            return SymbolicAnswer(f"I can see that {self._say(action)}, but I have no commonsense fact "
                                  "that explains why.", [action])
        reasons = []
        for t in causes[:3]:
            reasons.append(f"{PHRASES[action['predicate']].split()[0]} "
                           + {"Causes": "leads to", "Requires": "requires", "Prerequisite": "requires",
                              "HasSubevent": "involves"}.get(t["predicate"], "is usually done for")
                           + f" {t['object']}")
        if uses:
            reasons.append(f"{self._a(action['object'])} is used for {join(t['object'] for t in uses[:2])}")
        return SymbolicAnswer(f"{sentence(self._say(action))} A likely reason: {join(reasons)}.",
                              [action, *causes[:3], *uses[:2]])

    def _knowledge(self, query: Query) -> SymbolicAnswer:
        name = query.mentions[0].nodes[0]
        facts = self._about([name], query.predicates)[:3]
        if not facts:
            return SymbolicAnswer(f"I have no commonsense fact about that for the {base_label(name)}.")
        phrase = KNOWLEDGE_PHRASES[facts[0]["predicate"]]
        facts = [f for f in facts if f["predicate"] == facts[0]["predicate"]]
        return SymbolicAnswer(sentence(f"{self._a(name)} {phrase} {join(f['object'] for f in facts)}"), facts)

    def _events(self, query: Query) -> SymbolicAnswer:
        if not self.events:
            return SymbolicAnswer("I only have a still image, so I can't tell what happened over time.")
        nodes = {n for m in query.mentions for n in m.nodes}
        if query.mentions and not nodes:
            return SymbolicAnswer(f"I didn't see any {query.mentions[0].text} in the video.")
        found = [e for e in self.events if e["type"] in query.predicates
                 and (not nodes or nodes & set(e["entities"]))]
        if not found:
            return SymbolicAnswer("I didn't see that happen in the video.")
        shown = found[:6]
        text = join((f"at {e['time_s']:.1f} seconds, {self._event_text(e)}" for e in shown), "and")
        more = f" There were {len(found) - 6} more events." if len(found) > 6 else ""
        return SymbolicAnswer(sentence(text) + more, shown)
