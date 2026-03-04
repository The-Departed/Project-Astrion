from .graph_reasoner import GraphReasoner

class QAEngine:
    """
    Integrates GraphReasoner over an enriched scene graph using LLMs.
    """
    def __init__(self, enriched_graph_path: str, neo4j_uri: str, neo4j_user: str, neo4j_password: str, api_key: str):
        self.reasoner = GraphReasoner(enriched_graph_path, neo4j_uri, neo4j_user, neo4j_password, api_key)

    def answer(self, question: str) -> str:
        """Process user question and return natural language answer."""
        answer = self.reasoner.reason(question)
        return answer
