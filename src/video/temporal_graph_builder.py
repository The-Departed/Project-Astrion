def calculate_movement(bbox1, bbox2):
    if not bbox1 or not bbox2: return 0.0
    c1 = ((bbox1[0]+bbox1[2])/2, (bbox1[1]+bbox1[3])/2)
    c2 = ((bbox2[0]+bbox2[2])/2, (bbox2[1]+bbox2[3])/2)
    return ((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)**0.5

class TemporalGraphBuilder:
    def __init__(self, movement_threshold=20.0):
        self.movement_threshold = movement_threshold
        
    def build(self, prev_graph, curr_graph):
        event_candidates = []
        relation_transitions = []
        
        # gather entities
        prev_entities = {t["subject"]: t.get("bbox_subject") for t in prev_graph if "subject" in t}
        prev_entities.update({t["object"]: t.get("bbox_object") for t in prev_graph if "object" in t})
        
        curr_entities = {t["subject"]: t.get("bbox_subject") for t in curr_graph if "subject" in t}
        curr_entities.update({t["object"]: t.get("bbox_object") for t in curr_graph if "object" in t})
        
        # Appearance/Disappearance/Movement
        for entity in curr_entities:
            if entity not in prev_entities:
                event_candidates.append(f"{entity} appeared")
            else:
                movement = calculate_movement(prev_entities.get(entity), curr_entities.get(entity))
                if movement > self.movement_threshold:
                    event_candidates.append(f"{entity} moved")
                    
        for entity in prev_entities:
            if entity not in curr_entities:
                event_candidates.append(f"{entity} disappeared")
                
        # Relation changes
        prev_rels = {(t.get("subject"), t.get("object")): t.get("predicate") for t in prev_graph if t.get("subject") and t.get("object")}
        curr_rels = {(t.get("subject"), t.get("object")): t.get("predicate") for t in curr_graph if t.get("subject") and t.get("object")}
        
        for pair, curr_pred in curr_rels.items():
            prev_pred = prev_rels.get(pair)
            if prev_pred and prev_pred != curr_pred:
                relation_transitions.append(f"({pair[0]}, {prev_pred}, {pair[1]}) -> ({pair[0]}, {curr_pred}, {pair[1]})")
                
        return {
            "event_candidates": event_candidates,
            "relation_transitions": relation_transitions,
            "object_trajectories": curr_entities
        }
