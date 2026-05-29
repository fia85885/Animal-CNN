# Wild Animal Image Classifier 🐾

This project implements a Convolutional Neural Network (CNN) to classify images of wild animals into 6 distinct categories. The model uses **Transfer Learning** with a pre-trained **ResNet50** backbone to achieve high accuracy on a relatively small dataset.

## 📊 Dataset

The dataset was sourced from Kaggle: [Wild Animals Images Dataset](https://www.kaggle.com/datasets/whenamancodes/wild-animals-images).

It consists of approximately **1,725** images, pre-resized to `224x224` pixels.
The animals are categorized into the following 6 classes:
- Cheetah (343 images)
- Fox (250 images)
- Hyena (306 images)
- Lion (294 images)
- Tiger (269 images)
- Wolf (263 images)

### Getting the Data (KaggleHub Snippet)
You can easily download this dataset using the `kagglehub` python package:
```python
import kagglehub

# Download latest version
path = kagglehub.dataset_download("whenamancodes/wild-animals-images")
print("Path to dataset files:", path)
```

> **Note:** During the dataset preparation phase, we added a validation step to filter out permanently corrupted image files (e.g., using `PIL.Image.verify()`) to prevent `UnidentifiedImageError` crashes during training.

## 🛠️ Technology Stack
- **Python 3.11+**
- **PyTorch & Torchvision** (Model creation, GPU acceleration, and Data Augmentation)
- **Scikit-learn** (Stratified splitting & class weighting)
- **Matplotlib & Seaborn** (Data visualization & confusion matrix)
- **Pillow (PIL)** (Image handling and verification)

## 🧠 Model Architecture & Strategy

Because the dataset is small (~1,700 images for 6 classes), training a deep network from scratch would result in heavy overfitting. To combat this, we used the following strategies:

1. **Transfer Learning**: We utilized **ResNet50** (with `IMAGENET1K_V2` weights) as the feature extraction backbone. 
2. **Progressive Unfreezing (2 Phases)**:
    - **Phase 1**: The ResNet50 backbone was frozen, and we trained only a custom, fully-connected classification head (with Dropout for regularization) for 15 epochs.
    - **Phase 2**: We unfroze the deeper layers of the backbone (`layer3` and `layer4`) and fine-tuned the network for 25 epochs using differential learning rates (lower LR for the backbone, higher LR for the head).
3. **Heavy Data Augmentation**: To synthetically expand the dataset and prevent overfitting, we applied Random Cropping, Horizontal/Vertical Flipping, Random Rotations, Color Jittering, Gaussian Blur, and Random Erasing.
4. **Handling Imbalance**: We implemented a `WeightedRandomSampler` to ensure the model trains on an equal proportion of all classes, despite the slight class imbalance.

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/fia85885/Animal-CNN.git
   cd Animal-CNN
   ```
2. **Install dependencies:**
   Make sure you have [Conda](https://docs.conda.io/en/latest/miniconda.html) or a Python virtual environment set up. If you have an NVIDIA GPU, make sure to install the CUDA-enabled version of PyTorch for significantly faster training times (10-20x faster than CPU).
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   pip install matplotlib scikit-learn seaborn pillow
   ```
3. **Run the Jupyter Notebook:**
   Open `main.ipynb` in your IDE (like VS Code) or via `jupyter notebook`. Select your environment as the kernel, and run the cells sequentially from top to bottom!

## 📈 Results & Evaluation
The model evaluates its performance using a strictly isolated 10% test set. It generates:
- **Training/Validation Loss and Accuracy Curves**
- **Classification Report** (Precision, Recall, F1-Score per class)
- **Confusion Matrix Heatmap**
- **Visualized Predictions** showing the model's confidence percentages alongside the true labels.
