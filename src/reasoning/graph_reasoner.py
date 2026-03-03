"""
Performs reasoning over the enriched scene graph using parsed query intents.
"""
import json

class GraphReasoner:
    def __init__(self, enriched_graph_path: str):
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

    def reason(self, intent: dict) -> str:
        q_type = intent.get("query_type")
        entity = intent.get("entity")
        predicate = intent.get("predicate")

        if not entity:
            return "I couldn't understand the main subject of your question."

        # Filter all triplets involving the targeted entity
        entity_triplets = []
        for t in self.graph_data:
            s_label = t.get("subject", "").lower()
            o_label = t.get("object", "").lower()
            if entity in s_label or entity in o_label:
                entity_triplets.append(t)

        if not entity_triplets:
            return f"I don't see any {entity} in the scene."

        # 1. EXISTENCE
        if q_type == "existence":
            if predicate:
                pred_search = predicate.replace("_", " ")
                # Check if predicate exists for this entity
                for t in entity_triplets:
                    if pred_search in t.get("predicate", "").lower().replace("_", " "):
                        return f"Yes, the {entity} is {pred_search}."
                return f"No, I don't see the {entity} {pred_search}."
            return f"Yes, I see a {entity} in the scene."

        # 2. ATTRIBUTE
        elif q_type == "attribute":
            actions = []
            for t in entity_triplets:
                if entity in t.get("subject", "").lower():
                    actions.append(t.get("predicate", "").replace("_", " "))
            if actions:
                # Deduplicate and format output
                unique_actions = list(set(actions))
                if len(unique_actions) == 1:
                    return f"The {entity} is {unique_actions[0]}."
                else:
                    return f"The {entity} is " + ", ".join(unique_actions[:-1]) + " and " + unique_actions[-1] + "."
            return f"I'm not exactly sure what the {entity} is doing."

        # 3. RELATION
        elif q_type == "relation":
            if predicate:
                pred_search = predicate.replace("_", " ")
                objects = []
                for t in entity_triplets:
                    if entity in t.get("subject", "").lower() and pred_search in t.get("predicate", "").lower().replace("_", " "):
                        objects.append(t.get("object", ""))
                if objects:
                    return f"The {entity} is {pred_search} the {objects[0]}."
                return f"I don't see the {entity} {pred_search} anything."
            
            # General relation fallback
            relations = []
            for t in entity_triplets:
                if entity in t.get("subject", "").lower():
                    relations.append(f"{t.get('predicate')} {t.get('object')}")
            if relations:
                return f"The {entity} is " + " and ".join(list(set(relations))) + "."
                
            return f"I can't clearly see any relations for the {entity}."

        # 4. CAUSAL
        elif q_type == "causal":
            causes = []
            for t in entity_triplets:
                # Based on CSK knowledge we enriched
                pred_lower = t.get("predicate", "").lower()
                if entity in t.get("subject", "").lower() and "cause" in pred_lower:
                    causes.append(t.get("object", ""))
                elif entity in t.get("object", "").lower() and "cause" in pred_lower:
                    causes.append(t.get("subject", ""))
                     
            if causes:
                return f"The {entity} might be doing that because of {causes[0]}."
            return f"I don't have enough reasoning context to explain why."

        return "I didn't understand the question well enough to answer based on the scene."
