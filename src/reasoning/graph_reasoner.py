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
            Generate a Cypher query to retrieve information to answer the following question.
            
            Question: {question}
            
            Schema Context:
            {schema_info}
            
            CRITICAL RULES TO AVOID EMPTY RESULTS:
            1. ONLY query nodes with label `TempNode` and ALWAYS filter by `session_id = '{session_id}'`.
            2. DO NOT use strict relationship types (e.g., `[:CAPABLEOF]`). ALWAYS use generic relationships `-[r {{session_id: '{session_id}'}}]-` or `-[r]-` (but remember to filter `r.session_id` if returning it, or just use `-[r {{session_id: '{session_id}'}}]-`).
            3. DO NOT use strict `name = '...'` or `IN [...]` for target nodes. Instead, broaden your search by returning the entire local subgraph (e.g. `RETURN n.name, type(r), m.name`).
            4. If the user asks about an object (e.g., "what is the person doing"), just MATCH the person node using `CONTAINS` and RETURN all its connected nodes and relationships.
            5. Output ONLY the raw Cypher query text, with NO markdown formatting, NO backticks, and NO explanations.
            
            Example Format:
            MATCH (n:TempNode {{session_id: '{session_id}'}})-[r {{session_id: '{session_id}'}}]-(m:TempNode {{session_id: '{session_id}'}}) WHERE toLower(n.name) CONTAINS 'person' OR toLower(n.name) CONTAINS 'cat' RETURN n.name, type(r), m.name LIMIT 50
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
            You are an advanced Neuro-Symbolic Synthesizer.
            A user asked: "{question}"
            
            We ran a graph query and got these raw spatial/logical relationships: {str(records)}
            
            EXTREMELY STRICT INSTRUCTIONS:
            1. NEVER literally list out the relationships or raw objects (e.g. ABSOLUTELY DO NOT say "The person is inside a tennis racket" or "capable of noting small details").
            2. Spatial models often yield physically nonsensical edges (like a person "inside" a racket due to bounding box overlap). IGNORE the verbs/edges entirely!
            3. Look exclusively at the core nouns/objects involved (e.g., person, tennis racket, sports ball) and DEDUCE the single most logical real-world human action.
            4. If the objects are 'person', 'tennis racket', and 'sports ball', your ONLY answer should be something like: "The person is playing tennis."
            5. Output exactly one natural, conversational sentence giving the final deduced action. Do not explain your logic.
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
