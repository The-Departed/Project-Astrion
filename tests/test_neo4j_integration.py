"""Runs only against a disposable database: NEO4J_TEST_URI=bolt://localhost:7687 pytest tests"""
import os

import pytest

from conftest import triplet
from src.core.cskg_client import CSKGClient
from src.reasoning.graph_reasoner import GraphReasoner

URI = os.getenv("NEO4J_TEST_URI")
pytestmark = pytest.mark.skipif(not URI, reason="NEO4J_TEST_URI is not set")
A, B = [0, 0, 100, 100], [90, 0, 200, 100]


@pytest.fixture
def client():
    client = CSKGClient(URI, "neo4j", os.getenv("NEO4J_TEST_PASSWORD", ""))
    assert client.connected
    ids = ["cn:zqcat_n", "cn:zqcatalog_n", "cn:zqfeline", "cn:zqkitty"]
    with client.driver.session() as s:
        s.run("""MERGE (c:Entity {id: 'cn:zqcat_n'}) SET c.aliases = '["zqcat", "zqpuss"]'
                 MERGE (g:Entity {id: 'cn:zqcatalog_n'}) SET g.aliases = '["zqcatalog"]'
                 MERGE (f:Entity {id: 'cn:zqfeline'}) MERGE (k:Entity {id: 'cn:zqkitty'})
                 MERGE (c)-[:IsA {confidence: 1.0}]->(f) MERGE (g)-[:IsA {confidence: 1.0}]->(k)""").consume()
    yield client
    with client.driver.session() as s:
        s.run("MATCH (n:Entity) WHERE n.id IN $ids DETACH DELETE n", ids=ids).consume()
    client.close()


def test_lookup_is_exact(client):
    assert client.find_nodes_by_label("zqcat_1") == ["cn:zqcat_n"]
    assert client.find_nodes_by_label("zqpuss") == ["cn:zqcat_n"]
    assert client.find_nodes_by_label("zqca") == []
    assert [f["object"] for f in client.relations_from("zqcat_1", ["IsA"])] == ["zqfeline"]
    assert client.are_related("zqcat", "zqfeline", ["IsA"]) and not client.are_related("zqcat", "zqkitty", ["IsA"])


def reason(client, scene_file, cypher):
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return cypher if len(prompts) == 1 else "The cat is near the dog."

    reasoner = GraphReasoner(scene_file([triplet("cat_1", "near", "dog_1", A, B),
                                         {"subject": "cat_1", "predicate": "IsA", "object": "feline",
                                          "inferred": True, "confidence": 1.0}]), llm=llm, driver=client.driver)
    return reasoner.reason("Is the cat near the dog?"), prompts


def leftovers(client):
    with client.driver.session() as s:
        return s.run("MATCH (n:TempNode) RETURN count(n) AS n").single()["n"]


def test_llm_path_runs_the_query_and_reports_evidence(client, scene_file):
    result, prompts = reason(client, scene_file, """```cypher
MATCH (a:TempNode {session_id: $sid})-[r:near]-(b:TempNode {session_id: $sid})
WHERE a.label = 'cat' RETURN a.name, type(r), b.name
```""")
    assert result.method == "llm+cypher", result.note
    assert result.records == [{"a.name": "cat_1", "type(r)": "near", "b.name": "dog_1"}]
    assert [(f["subject"], f["predicate"], f["object"]) for f in result.facts] == [("cat_1", "near", "dog_1")]
    assert "dog_1" in prompts[1] and leftovers(client) == 0


@pytest.mark.parametrize("cypher", ["MATCH (n) DETACH DELETE n", "MATCH (n:TempNode {session_id: $sid} RETURN",
                                    "MATCH (n:TempNode {session_id: $sid}) WHERE n.name = 'x' RETURN n.name"])
def test_bad_or_empty_queries_fall_back_and_clean_up(client, scene_file, cypher):
    result, _ = reason(client, scene_file, cypher)
    assert result.method == "symbolic" and result.answer.startswith("Yes") and result.note
    assert leftovers(client) == 0


def test_database_refuses_writes_in_a_read_transaction(client):
    with client.driver.session() as s, pytest.raises(Exception, match="(?i)writ"):
        s.execute_read(lambda tx: tx.run("CREATE (n:TempNode) RETURN n").consume())
