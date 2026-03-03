"""
QA Engine orchestrates query parsing and graph reasoning.
"""
from .graph_query_parser import GraphQueryParser
from .graph_reasoner import GraphReasoner

class QAEngine:
    """
    Integrates query parser and reasoner over an enriched scene graph.
    """
    def __init__(self, enriched_graph_path: str):
        self.parser = GraphQueryParser()
        self.reasoner = GraphReasoner(enriched_graph_path)

    def answer(self, question: str) -> str:
        """Process user question and return natural language answer."""
        intent = self.parser.parse(question)
        answer = self.reasoner.reason(intent)
        return answer
