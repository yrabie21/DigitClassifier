import os
import numpy as np
from skimage.io import imread
from skimage.transform import resize
from sklearn.metrics import accuracy_score
import joblib


class DigitClassifierTest:
    def __init__(self, model_path, test_dir):
        self.model_path = model_path
        self.test_dir = test_dir
        self.model = None
        self.test_images = []
        self.test_labels = []

    def load_model(self):
        self.model = joblib.load(self.model_path)
        print("Model loaded successfully.")

    def load_dataset(self):
        for filename in os.listdir(self.test_dir):
            if filename.endswith('.png') or filename.endswith('.jpg'):
                label = int(filename[0])  
                path = os.path.join(self.test_dir, filename)

                # Load the image in grayscale
                img = imread(path, as_gray=True)

                # pad the image to center the digit before shrinking
                padded = np.pad(img, ((20, 20), (20, 20)), mode='constant', constant_values=1.0)

                # Resize to match the 8x8 shape of the training dataset
                img_resized = resize(padded, (8, 8))

                #  Invert the image: make digits white on black background
                img_inverted = 1.0 - img_resized

                # Flatten and scale to 0–16 like sklearn's digit dataset
                img_flattened = img_inverted.flatten() * 16

                self.test_images.append(img_flattened)
                self.test_labels.append(label)


        # Convert lists to numpy arrays
        self.test_images = np.array(self.test_images)
        self.test_labels = np.array(self.test_labels)

    def test_model(self):
        self.load_dataset()
        predicted = self.model.predict(self.test_images)
        accuracy = accuracy_score(self.test_labels, predicted)
        print("Actual labels:   ", self.test_labels)
        print("Predicted labels:", predicted)
        print(f"Accuracy: {accuracy * 100:.2f}%")

# Run test
if __name__ == "__main__":
    tester = DigitClassifierTest("mlp_model.pkl", "test_images")
    tester.load_model()
    tester.test_model()
