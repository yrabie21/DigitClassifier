# 🔢 Handwritten Digit Classifier

A **Python machine learning project** that trains a Multi-Layer Perceptron (MLP) neural network to recognize handwritten digits (0–9) and tests it against custom hand-drawn images. Built with **scikit-learn** and **scikit-image**.

---

## ✨ Features

- **MLP Neural Network** — Single hidden layer (64 neurons) with ReLU activation
- **Automatic Training** — Uses sklearn's built-in 8×8 digits dataset (1,797 samples)
- **Custom Image Testing** — Load and classify your own hand-drawn digit images
- **Image Preprocessing Pipeline** — Grayscale conversion → padding → resize → inversion → scaling
- **High Accuracy** — Achieves ~97%+ accuracy on the test set

---

## 📁 Project Structure

```
DigitClassifier/
├── train_model.py        # Train the MLP model and save to disk
├── test_model.py         # Load model and test against custom images
├── test_images/          # Hand-drawn digit images for testing
│   ├── 0_test.png
│   ├── 1_test.png
│   ├── 2_test.png
│   ├── 3_test.png
│   ├── 4_test.png
│   ├── 5_test.png
│   └── 6_test.png
└── requirements.txt      # Python dependencies
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+

### Setup

```bash
# Clone the repository
git clone https://github.com/yrabie21/DigitClassifier.git
cd DigitClassifier

# Install dependencies
pip install -r requirements.txt
```

### Train the Model

```bash
python train_model.py
```

**Output:**
```
Accuracy: 97.50%
Model saved to 'mlp_model.pkl'
```

### Test with Custom Images

```bash
python test_model.py
```

**Output:**
```
Model loaded successfully.
Actual labels:    [0 1 2 3 4 5 6]
Predicted labels: [0 1 2 3 4 5 6]
Accuracy: 100.00%
```

---

## 🧠 How It Works

### Training (`train_model.py`)

1. Loads sklearn's built-in digits dataset (8×8 grayscale images, 1,797 samples)
2. Splits into 80% training / 20% test
3. Trains an `MLPClassifier` with a 64-neuron hidden layer
4. Evaluates accuracy on the test split
5. Saves the trained model to `mlp_model.pkl`

### Testing (`test_model.py`)

1. Loads the saved model from disk
2. Reads custom PNG/JPG images from `test_images/`
3. Preprocesses each image through a pipeline:
   - Convert to grayscale
   - Pad with white border (centers the digit)
   - Resize to 8×8 pixels
   - Invert colors (digits become white-on-black)
   - Flatten and scale pixel values to 0–16 range
4. Runs predictions and compares against expected labels
5. Reports accuracy

### Image Naming Convention

Test images must be named with the digit label as the first character:
```
0_test.png  →  expected label: 0
3_test.png  →  expected label: 3
9_mydigit.jpg  →  expected label: 9
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3 |
| ML Framework | scikit-learn (MLPClassifier) |
| Image Processing | scikit-image |
| Serialization | joblib |
| Data Handling | NumPy |

---

## 📊 Model Details

| Parameter | Value |
|---|---|
| Architecture | Multi-Layer Perceptron (MLP) |
| Hidden Layers | 1 × 64 neurons |
| Activation | ReLU |
| Max Iterations | 500 |
| Input Shape | 64 features (8×8 flattened) |
| Output Classes | 10 (digits 0–9) |
| Training Accuracy | ~97.5% |

---

## 🖼️ Adding Your Own Test Images

1. Draw a digit on a white background
2. Save as PNG or JPG
3. Name the file starting with the correct digit (e.g., `7_my_drawing.png`)
4. Place it in the `test_images/` folder
5. Run `python test_model.py`

---

## 👤 Author

**Youssef Mohamed Rabie** — [GitHub](https://github.com/yrabie21)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
