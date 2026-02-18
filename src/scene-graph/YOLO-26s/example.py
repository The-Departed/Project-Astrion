from inference import YOLOPredictor, print_predictions

def main():
    # Example usage
    # Using 'yolo26s.pt' (Small version).
    predictor = YOLOPredictor(weights_path="yolo26s.pt") # Ensure weights exist or use default
    image_path = "path/to/your/image.jpg"
    
    try:
        detections = predictor.predict(image_path)
        print_predictions(detections)
    except Exception as e:
        print(f"Error running inference: {e}")
        print("Note: Ensure 'ultralytics' is installed and image path is correct.")

if __name__ == "__main__":
    main()
