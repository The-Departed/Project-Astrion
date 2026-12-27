"""
Reasons over an enriched scene graph.

With Gemini and Neo4j available, the LLM writes a Cypher query, Neo4j executes it and the
LLM phrases the result. Otherwise, or when that path fails or finds nothing, the
deterministic symbolic reasoner answers. Both report the evidence they used.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from neo4j import GraphDatabase

from src.core import config
from src.core.labels import base_label
from .symbolic_reasoner import SymbolicReasoner

LOGGER = logging.getLogger(__name__)

_FORBIDDEN = re.compile(
    r"\b(create|merge|delete|detach|set|remove|drop|call|load|foreach|grant|deny|revoke|alter|use)\b", re.I)
_STRINGS = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"")
MAX_RECORDS = 50


class UnsafeQueryError(ValueError):
    pass


@dataclass
class ReasoningResult:
    answer: str
    method: str  # "llm+cypher" or "symbolic"
    cypher: Optional[str] = None
    records: List[Dict[str, Any]] = field(default_factory=list)
    facts: List[Dict[str, Any]] = field(default_factory=list)
    note: Optional[str] = None  # why the LLM path was not used

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def relation_type(predicate: str) -> str:
    """A predicate that is safe to place in Cypher, where relationship types cannot be parameters."""
    return re.sub(r"\W", "_", str(predicate)) or "RELATED_TO"


def check_read_only(query: str) -> str:
    """Rejects generated Cypher that could write, call procedures or leave this scene."""
    bare = _STRINGS.sub("''", query)
    if not re.match(r"\s*(optional\s+match|match|with|unwind)\b", bare, re.I):
        raise UnsafeQueryError("The generated query does not start with MATCH.")
    found = _FORBIDDEN.search(bare)
    if found:
        raise UnsafeQueryError(f"The generated query uses the forbidden keyword {found.group(0).upper()}.")
    if "$sid" not in bare:
        raise UnsafeQueryError("The generated query is not limited to the current scene.")
    return query


def gemini(api_key: str, model: str = config.GEMINI_MODEL) -> Callable[[str], str]:
    from google import genai

    client = genai.Client(api_key=api_key)

    def ask(prompt: str) -> str:
        return (client.models.generate_content(model=model, contents=prompt).text or "").strip()

    return ask


class GraphReasoner:
    def __init__(self, enriched_graph_path: str, neo4j_uri: str = config.NEO4J_URI,
                 neo4j_user: str = config.NEO4J_USER, neo4j_password: str = config.NEO4J_PASSWORD,
                 api_key: str = config.GEMINI_API_KEY, llm: Optional[Callable[[str], str]] = None,
                 driver: Any = None):
        data = json.loads(Path(enriched_graph_path).read_text(encoding="utf-8"))
        self.graph_data = data["triplets"] if isinstance(data, dict) else data
        self.events = data.get("events", []) if isinstance(data, dict) else []
        self.symbolic = SymbolicReasoner(self.graph_data, self.events)

        self.unavailable: Optional[str] = None
        self.llm, self.driver = llm, driver
        if self.llm is None:
            if not api_key:
                self.unavailable = "GEMINI_API_KEY is not set"
                return
            try:
                self.llm = gemini(api_key)
            except Exception as error:
                self.unavailable = f"Gemini could not be initialised: {error}"
                return
        if self.driver is None:
            self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password), connection_timeout=5)
            try:
                self.driver.verify_connectivity()
            except Exception as error:
                LOGGER.warning("Neo4j is not reachable: %s", error)
                self.unavailable = "Neo4j is not reachable"

    def _upload_to_neo4j(self, session_id: str) -> None:
        by_type: Dict[str, List[Dict[str, Any]]] = {}
        for t in self.graph_data:
            by_type.setdefault(relation_type(t["predicate"]), []).append({
                "s": t["subject"], "sl": base_label(t["subject"]), "o": t["object"], "ol": base_label(t["object"]),
                "props": {"confidence": t.get("confidence"), "inferred": bool(t.get("inferred")),
                          "first_seen_s": t.get("first_seen_s"), "last_seen_s": t.get("last_seen_s"),
                          "session_id": session_id}})
        with self.driver.session() as session:
            for name, rows in by_type.items():
                session.run(f"""
                    UNWIND $rows AS row
                    MERGE (s:TempNode {{name: row.s, session_id: $sid}}) SET s.label = row.sl
                    MERGE (o:TempNode {{name: row.o, session_id: $sid}}) SET o.label = row.ol
                    CREATE (s)-[r:`{name}`]->(o) SET r = row.props
                    """, rows=rows, sid=session_id).consume()

    def _cleanup_neo4j(self, session_id: str) -> None:
        try:
            with self.driver.session() as session:
                session.run("MATCH (n:TempNode {session_id: $sid}) DETACH DELETE n", sid=session_id).consume()
        except Exception as error:
            LOGGER.warning("Could not remove the temporary scene %s: %s", session_id, error)

    def _cypher_prompt(self, question: str) -> str:
        scene = [t for t in self.graph_data if not t.get("inferred")]
        nodes = sorted({t[k] for t in scene for k in ("subject", "object")})
        visual = sorted({relation_type(t["predicate"]) for t in scene})
        common = sorted({relation_type(t["predicate"]) for t in self.graph_data if t.get("inferred")})
        return f"""You translate questions about a scene into one read-only Neo4j Cypher query.

Question: {question}

Graph:
- Nodes have the label TempNode and the properties name (unique, e.g. person_1), label (class, e.g. person)
  and session_id.
- Scene objects (names): {', '.join(nodes)}
- Visual relationship types: {', '.join(visual)}
- Commonsense relationship types: {', '.join(common) or 'none'}. Causal ones start at a node named after
  the action, e.g. (:TempNode {{name: 'sitting_on'}})-[:Causes]->(...).
- Relationships have the properties confidence and, for videos, first_seen_s and last_seen_s.

Rules:
1. Put {{session_id: $sid}} on every node you match. $sid is supplied as a parameter.
2. Only read: MATCH, OPTIONAL MATCH, WHERE, WITH, UNWIND, RETURN, ORDER BY, LIMIT.
3. Match classes with the label property, using the names listed above (a sofa may be listed as couch).
4. "on" may be stored as on, sitting_on, standing_on or riding. "next to" is near, in either direction.
5. Return node names and type(r), so that the result explains itself.
6. Output only the query, without markdown.

Example:
MATCH (n:TempNode {{session_id: $sid}})-[r]->(m:TempNode {{session_id: $sid}})
WHERE n.label = 'cat' RETURN n.name, type(r), m.name"""

    def _answer_prompt(self, question: str, records: List[Dict[str, Any]]) -> str:
        timeline = "\n".join(f"- {e['time_s']:.1f}s: {e['text']}" for e in self.events[:60])
        return f"""A user asked about a scene: "{question}"

Facts found in the scene:
{json.dumps(records, default=str)}
{'Timeline of the video, in order:' + chr(10) + timeline if timeline else ''}

Answer in one or two clear, conversational sentences, using only the facts above.
Say "person 2" for person_2. Do not mention graphs, queries or databases.
If the facts do not answer the question, say that you cannot tell from the scene."""

    def _supporting_facts(self, cypher: str, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Scene-graph facts that connect the things the query named and returned."""
        def strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for item in value.values():
                    yield from strings(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    yield from strings(item)

        returned = {s for r in records for s in strings(r)}
        named = returned | {s[1:-1] for s in _STRINGS.findall(cypher)}
        types = {t["predicate"] for t in self.graph_data if relation_type(t["predicate"]) in returned
                 or re.search(rf":\s*`?{re.escape(relation_type(t['predicate']))}\b", cypher)
                 or re.search(rf"\|\s*:?`?{re.escape(relation_type(t['predicate']))}\b", cypher)}
        facts = [t for t in self.graph_data
                 if (t["subject"] in named or base_label(t["subject"]) in named)
                 and (t["object"] in named or base_label(t["object"]) in named)
                 and (not types or t["predicate"] in types)]
        return facts[:10]

    def _reason_with_llm(self, question: str) -> Optional[ReasoningResult]:
        session_id = str(uuid.uuid4())
        try:
            self._upload_to_neo4j(session_id)
            raw = self.llm(self._cypher_prompt(question))
            cypher = re.sub(r"^```(?:cypher)?|```$", "", raw.strip(), flags=re.M).strip().rstrip(";")
            check_read_only(cypher)
            with self.driver.session() as session:
                records = session.execute_read(
                    lambda tx: [r.data() for r in tx.run(cypher, sid=session_id).fetch(MAX_RECORDS)])
            LOGGER.info("Cypher: %s -> %d records", cypher, len(records))
            if not records and not self.events:
                return None
            answer = self.llm(self._answer_prompt(question, records))
            if not answer:
                return None
            facts = self._supporting_facts(cypher, records)
            return ReasoningResult(answer, "llm+cypher", cypher, records, facts)
        finally:
            self._cleanup_neo4j(session_id)

    def reason(self, question: str) -> ReasoningResult:
        if not self.graph_data:
            return ReasoningResult("I can't see any objects in the scene.", "symbolic")
        note = self.unavailable
        if note is None:
            try:
                result = self._reason_with_llm(question)
                if result:
                    return result
                note = "The generated query found nothing"
            except Exception as error:
                LOGGER.exception("LLM reasoning failed, using the symbolic reasoner")
                note = f"LLM reasoning failed ({type(error).__name__})"
        symbolic = self.symbolic.answer(question)
        if symbolic is None:
            return ReasoningResult("I can't answer that question from this scene.", "symbolic", note=note)
        return ReasoningResult(symbolic.answer, "symbolic", facts=symbolic.facts, note=note)

    def close(self) -> None:
        if self.driver:
            self.driver.close()
