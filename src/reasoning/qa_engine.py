from .graph_reasoner import GraphReasoner, ReasoningResult


class QAEngine:
    """Answers questions about one enriched scene graph. Neo4j and Gemini settings default to .env."""

    def __init__(self, enriched_graph_path: str, *args, **kwargs):
        self.reasoner = GraphReasoner(enriched_graph_path, *args, **kwargs)

    def explain(self, question: str) -> ReasoningResult:
        """The answer together with the query, records and facts behind it."""
        return self.reasoner.reason(question)

    def answer(self, question: str) -> str:
        return self.explain(question).answer

    def close(self) -> None:
        self.reasoner.close()
