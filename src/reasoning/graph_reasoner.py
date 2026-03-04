"""
Performs reasoning over the enriched scene graph using LLM and Neo4j Cypher querying.
"""
import json
import uuid
from neo4j import GraphDatabase
import google.generativeai as genai
import os

class GraphReasoner:
    def __init__(self, enriched_graph_path: str, neo4j_uri: str, neo4j_user: str, neo4j_password: str, api_key: str):
        self.graph_data = []
        try:
            with open(enriched_graph_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict) and "triplets" in data:
                    self.graph_data = data["triplets"]
                elif isinstance(data, list):
                    self.graph_data = data
        except Exception as e:
            print(f"Error loading graph for reasoning: {e}")

        # Setup Neo4j
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        
        # Setup Gemini
        os.environ["GEMINI_API_KEY"] = api_key
        genai.configure(api_key=api_key)
        self.llm = genai.GenerativeModel('gemini-2.5-flash')
        
    def _upload_to_neo4j(self, session_id: str):
        """Uploads the current graph to Neo4j tagged with a session ID."""
        with self.driver.session() as session:
            for t in self.graph_data:
                subj = t.get("subject", "").replace("'", "\\'")
                obj = t.get("object", "").replace("'", "\\'")
                pred = t.get("predicate", "RELATED_TO").upper().replace(" ", "_").replace("'", "\\'")
                
                query = f"""
                MERGE (s:TempNode {{name: '{subj}', session_id: '{session_id}'}})
                MERGE (o:TempNode {{name: '{obj}', session_id: '{session_id}'}})
                MERGE (s)-[:{pred} {{session_id: '{session_id}'}}]->(o)
                """
                session.run(query)

    def _cleanup_neo4j(self, session_id: str):
        """Removes the temporary graph from Neo4j."""
        with self.driver.session() as session:
            session.run("MATCH (n:TempNode {session_id: $sid}) DETACH DELETE n", sid=session_id)

    def reason(self, question: str) -> str:
        if not self.graph_data:
            return "I don't have enough visual context to answer that."

        session_id = str(uuid.uuid4())
        
        try:
            # 1. Upload temporal graph to Neo4j
            self._upload_to_neo4j(session_id)
            
            # 2. Extract schema for LLM
            preds = set([t.get("predicate", "").upper().replace(" ", "_") for t in self.graph_data])
            nodes = set([t.get("subject", "") for t in self.graph_data] + [t.get("object", "") for t in self.graph_data])
            
            schema_info = f"""
            Node Label: TempNode
            Node Properties: name (String), session_id (String)
            Available Nodes (names): {', '.join(nodes)}
            Available Relationship Types: {', '.join(preds)}
            Session ID to filter on: {session_id}
            """

            # 3. LLM Generates Cypher
            prompt_cypher = f"""
            You are an expert Neo4j Cypher query generator.
            Generate a Cypher query to answer the following question.
            
            Question: {question}
            
            Schema Context:
            {schema_info}
            
            Rules:
            1. ONLY query nodes with label `TempNode`.
            2. ALWAYS include the filter `session_id = '{session_id}'` on ALL nodes and relationships you MATCH.
            3. Do not use any string matching functions like `toLower()` unless absolutely necessary, prefer direct matches or `CONTAINS`.
            4. Output ONLY the raw Cypher query text, with NO markdown formatting, NO backticks, and NO explanations.
            
            Example Format:
            MATCH (n:TempNode {{session_id: '{session_id}'}})-[r {{session_id: '{session_id}'}}]->(m:TempNode {{session_id: '{session_id}'}}) WHERE n.name = 'cat' RETURN m.name, type(r)
            """
            
            cypher_resp = self.llm.generate_content(prompt_cypher)
            cypher_query = cypher_resp.text.strip().replace('```cypher', '').replace('```', '').strip()
            
            print("Generated Cypher Query:", cypher_query)
            
            # 4. Execute Cypher
            with self.driver.session() as session:
                result = session.run(cypher_query)
                records = [dict(record) for record in result]
            
            print("Query Results:", records)
            
            # 5. LLM Generates Natural Answer
            prompt_answer = f"""
            You are a helpful AI assistant analyzing a scene graph.
            A user asked: "{question}"
            
            We ran a graph database query and obtained the following raw results representing the objects and relationships in the scene:
            {str(records)}
            
            Based ONLY on the results above, answer the user's question clearly, concisely, and conversationally in one or two sentences. 
            Do not mention the graph, cypher, query, or database. If the results are empty, state that you cannot see evidence in the scene to answer the question.
            """
            
            answer_resp = self.llm.generate_content(prompt_answer)
            final_answer = answer_resp.text.strip()
            
            return final_answer
            
        except Exception as e:
            error_msg = str(e)
            print(f"Error reasoning over Neo4j with LLM: {error_msg}")
            raise RuntimeError(f"Reasoning Error: {error_msg}") from e
        finally:
            # 6. Cleanup
            self._cleanup_neo4j(session_id)

    def close(self):
        self.driver.close()
