# Cats vs Dogs Image Classification

This project compares a small convolutional neural network trained from scratch with an ImageNet-pretrained VGG16 fine-tuned to classify cats and dogs. The notebook includes exploratory analysis, validation-based checkpointing, held-out test metrics, precision-recall curves, misclassification examples, and conclusions.

## Dataset

Place the provided 5,000-image subset in this layout:

- `data/dogs_vs_cats_small/train/{cat,dog}/`
- `data/dogs_vs_cats_small/validation/{cat,dog}/`
- `data/dogs_vs_cats_small/test/{cat,dog}/`

The notebook expects 2,000 training, 1,000 validation, and 2,000 test images. The dataset and generated checkpoints are excluded from Git because image/model files are large; retain the provided dataset locally when running the notebook.

## Run the notebook

1. Create and activate a Python environment supported by PyTorch and torchvision.
2. Install `torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`, `Pillow`, `scikit-learn`, and Jupyter.
3. Open `lab.ipynb` and run the cells in order. The preliminary subset-generation cell is retained for context; the subsequent analysis uses the prepared `data/dogs_vs_cats_small` directory.
4. VGG16's pretrained ImageNet feature weights are downloaded on first use. Training is configured to run on CPU or CUDA, if available.

Best model checkpoints are written to `models/` and are selected using validation loss. Final comparisons use the separate test split.
