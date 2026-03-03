"""
Converts natural language question into structured query intent.
"""
import re

class GraphQueryParser:
    def parse(self, text: str) -> dict:
        text = text.lower().replace("?", "").replace(".", "").strip()
        
        intent = {
            "query_type": "unknown",
            "entity": None,
            "predicate": None
        }
        
        # 1. Existence Query: "Is the person sitting?" or "Is there a dog?"
        if text.startswith("is the ") or text.startswith("is there a "):
            intent["query_type"] = "existence"
            text_sub = text.replace("is there a ", "").replace("is the ", "")
            parts = text_sub.split()
            if len(parts) == 1:
                intent["entity"] = parts[0]
            elif len(parts) > 1:
                intent["entity"] = parts[0]
                intent["predicate"] = "_".join(parts[1:])
            return intent
                
        # 4. Causal Query: "Why is the person sitting?"
        if text.startswith("why is the ") or text.startswith("why are the "):
            intent["query_type"] = "causal"
            text_sub = text.replace("why is the ", "").replace("why are the ", "")
            parts = text_sub.split()
            if len(parts) > 0:
                intent["entity"] = parts[0]
            if len(parts) > 1:
                intent["predicate"] = "_".join(parts[1:])
            return intent
                
        # 2. Attribute / 3. Relation Query: "What is the cat sitting on?" or "What is the dog doing?"
        if text.startswith("what is the ") or text.startswith("what are the "):
            text_sub = text.replace("what is the ", "").replace("what are the ", "")
            parts = text_sub.split()
            if len(parts) >= 1:
                intent["entity"] = parts[0]
                action = " ".join(parts[1:])
                if action == "doing":
                    intent["query_type"] = "attribute"
                elif action:
                    intent["query_type"] = "relation"
                    intent["predicate"] = action.replace(" ", "_")
            return intent
            
        return intent
