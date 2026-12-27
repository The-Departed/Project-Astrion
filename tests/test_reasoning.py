import pytest

from conftest import triplet
from src.evaluation.evaluate_qa import evaluate
from src.reasoning.graph_reasoner import GraphReasoner, UnsafeQueryError, check_read_only, relation_type

A, B = [0, 0, 100, 100], [90, 0, 200, 100]


def test_qa_benchmark():
    report = evaluate()
    wrong = [(r["question"], r["answer"]) for r in report["rows"] if not r["correct"]]
    assert not wrong


@pytest.mark.parametrize("query", [
    "MATCH (n) DETACH DELETE n", "MATCH (n:TempNode {session_id: $sid}) SET n.x = 1 RETURN n",
    "CREATE (n {session_id: $sid})", "MATCH (n {session_id: $sid}) CALL db.labels() YIELD label RETURN label",
    "LOAD CSV FROM 'http://x/$sid' AS l RETURN l", "MATCH (n:Entity) RETURN n",
    "MATCH (n:Entity) WHERE n.name = '$sid' RETURN n", "I am sorry, I cannot do that",
])
def test_unsafe_cypher_is_rejected(query):
    with pytest.raises(UnsafeQueryError):
        check_read_only(query)


def test_read_query_with_keyword_inside_a_string_is_allowed():
    check_read_only("MATCH (n:TempNode {session_id: $sid}) WHERE n.name = 'set of keys' RETURN n.name")


def test_relation_type_cannot_break_out_of_cypher():
    assert relation_type("on`]->() DETACH DELETE n //").isidentifier()


def test_symbolic_answer_explains_itself(scene_file):
    path = scene_file([triplet("cat", "near", "dog", A, B)])
    result = GraphReasoner(path, api_key="").reason("Is the cat next to the dog?")
    assert result.method == "symbolic" and "GEMINI_API_KEY" in result.note
    assert [(f["subject"], f["predicate"], f["object"]) for f in result.facts] == [("cat", "near", "dog")]


def test_llm_failure_falls_back(scene_file):
    class Session:
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def run(self, *_, **__): raise ConnectionError("down")

    class Driver:
        def session(self): return Session()
        def close(self): pass

    path = scene_file([triplet("cat", "near", "dog", A, B)])
    result = GraphReasoner(path, llm=lambda _: "", driver=Driver()).reason("Is the cat near the dog?")
    assert result.answer.startswith("Yes") and "ConnectionError" in result.note


def test_empty_and_unknown(scene_file):
    assert "can't see" in GraphReasoner(scene_file([]), api_key="").reason("What is there?").answer
    path = scene_file([triplet("cat", "near", "dog", A, B)])
    assert "can't answer" in GraphReasoner(path, api_key="").reason("What is the capital of France?").answer
