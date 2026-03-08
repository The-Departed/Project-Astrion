def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

class ObjectTracker:
    def __init__(self, max_lost=5):
        self.active_objects = {}  # {id: {"bbox": [...], "label": "person", "lost_frames": 0}}
        self.next_id = 1
        self.max_lost = max_lost

    def update(self, detections):
        """
        detections: list of dicts {"bbox": [x1,y1,x2,y2], "label": "person"}
        returns: list of dicts with updated "id" e.g. "person_1"
        """
        tracked_detections = []
        unmatched_detections = list(detections)
        
        # Match with active objects
        matched_active_ids = set()
        for idx, det in enumerate(unmatched_detections):
            best_iou = 0.3 # default threshold
            best_id = None
            for obj_id, obj_data in self.active_objects.items():
                if obj_id in matched_active_ids:
                    continue
                if obj_data["label"] != det["label"]:
                    continue
                iou = compute_iou(det["bbox"], obj_data["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_id = obj_id
            
            if best_id is not None:
                matched_active_ids.add(best_id)
                self.active_objects[best_id]["bbox"] = det["bbox"]
                self.active_objects[best_id]["lost_frames"] = 0
                tracked_det = det.copy()
                tracked_det["id"] = f"{det['label']}_{best_id}"
                tracked_detections.append(tracked_det)
                unmatched_detections[idx] = None
                
        # Handle unmatched active objects
        objects_to_remove = []
        for obj_id, obj_data in self.active_objects.items():
            if obj_id not in matched_active_ids:
                obj_data["lost_frames"] += 1
                if obj_data["lost_frames"] > self.max_lost:
                    objects_to_remove.append(obj_id)
                    
        for obj_id in objects_to_remove:
            del self.active_objects[obj_id]
            
        # Register new objects
        for det in unmatched_detections:
            if det is not None:
                new_id = self.next_id
                self.next_id += 1
                self.active_objects[new_id] = {
                    "bbox": det["bbox"],
                    "label": det["label"],
                    "lost_frames": 0
                }
                tracked_det = det.copy()
                tracked_det["id"] = f"{det['label']}_{new_id}"
                tracked_detections.append(tracked_det)
                
        return tracked_detections

    def track_graph(self, raw_triplets):
        """Processes the neural triplets to inject object tracking IDs."""
        detections = []
        seen_bboxes = set()
        
        for t in raw_triplets:
            for entity_type in ["subject", "object"]:
                bbox = tuple(t.get(f"bbox_{entity_type}", [0,0,0,0]))
                label = t.get(entity_type, "")
                if bbox != (0,0,0,0) and bbox not in seen_bboxes and label:
                    seen_bboxes.add(bbox)
                    detections.append({"bbox": list(bbox), "label": label})
                    
        tracked = self.update(detections)
        
        # map back to triplets
        bbox_to_id = {tuple(d["bbox"]): d["id"] for d in tracked}
        
        updated_triplets = []
        for t in raw_triplets:
            new_t = t.copy()
            sub_bbox = tuple(t.get("bbox_subject", [0,0,0,0]))
            obj_bbox = tuple(t.get("bbox_object", [0,0,0,0]))
            
            if sub_bbox in bbox_to_id:
                new_t["subject"] = bbox_to_id[sub_bbox]
            if obj_bbox in bbox_to_id:
                new_t["object"] = bbox_to_id[obj_bbox]
                
            updated_triplets.append(new_t)
            
        return updated_triplets
