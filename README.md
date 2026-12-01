# Cats vs Dogs Image Classification Lab

This lab compares a convolutional neural network trained from scratch with an ImageNet-pretrained VGG16 fine-tuned to classify cat and dog images. The analysis and code are in [`lab.ipynb`](./lab.ipynb).

## Setup

1. Use Python and PyTorch/torchvision versions compatible with your operating system and hardware.
2. From the project directory, create and activate a virtual environment in PowerShell:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install torch torchvision numpy pandas matplotlib Pillow scikit-learn jupyter ipykernel
   ```

   For CUDA training, install the PyTorch build that matches your CUDA setup using the official PyTorch installation instructions.
3. Keep the provided 5,000-image dataset at:

   ```text
   data/dogs_vs_cats_small/
   ```

   It should have `train`, `validation`, and `test` folders, each containing `cat` and `dog` subfolders. The expected split sizes are 2,000 training images, 1,000 validation images, and 2,000 test images. The dataset and generated model files are excluded from Git.

## How to Run

1. Open `lab.ipynb` in VS Code with the Jupyter extension.
2. Select the `.venv` Python kernel (or another environment with the required packages).
3. Run the notebook from top to bottom. The preliminary data-preparation cell detects the provided split folders and skips copying when they already exist.
4. On first run, torchvision downloads the pretrained VGG16 ImageNet feature weights. Training uses CUDA when available and otherwise runs on CPU.

The best checkpoints are saved under `models/` based on validation loss. The notebook evaluates the saved best versions on the held-out test set.

## Notebook Summary

- **Exploratory data analysis:** counts images by split and class, summarizes original image dimensions, and plots class counts and example images. The supplied dataset is balanced across cats and dogs.
- **Preprocessing:** resizes images to a consistent size, applies ImageNet normalization, and uses random horizontal flips and mild color augmentation only for training data.
- **Small CNN:** defines a convolutional baseline trained from scratch with cross-entropy loss, validation-loss checkpointing, and early stopping.
- **Fine-tuned VGG16:** initializes ImageNet-pretrained VGG16 features, replaces the classifier for two classes, freezes earlier feature blocks, and fine-tunes the final block. Training and validation learning curves are plotted to assess overfitting.
- **Model comparison:** reloads the best checkpoints and compares held-out test accuracy, confusion matrices, per-class precision/recall/F1, and precision-recall curves.
- **Error analysis and conclusions:** displays misclassified test images with true and predicted labels and confidence, then summarizes model performance, validation behavior, and observed errors.
