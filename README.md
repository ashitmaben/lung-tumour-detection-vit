# lung-tumour-detection-vit
Automated lung tumour detection from CT scans using Vision Transformers (ViT). Achieves 95% accuracy
Lung tumour detection using Vision Transformers (ViT)
Automated classification of CT lung scans as normal or abnormal using a fine-tuned Vision Transformer, with integrated functional lung capacity estimation.

Problem
Manual review of CT scans for lung abnormalities is time-consuming and subject to inter-observer variability. Early and reliable detection is critical for improving patient outcomes. This project applies a Vision Transformer (ViT) to automate binary classification of lung CT slices, and estimates functional lung capacity from segmentation masks.

Dataset
Source: Finding Lungs in CT Data — Kaggle (kmader)
Size: 267 CT slice images (2D .tif) with paired lung segmentation masks
Classes:

Normal (lung area ratio ≥ 35% of slice)
Abnormal (lung area ratio < 35% — indicates compressed or reduced lung volume)

Split: 70% train / 15% validation / 15% test (stratified)

Approach
Preprocessing

Resized all images to 224 × 224 (ViT input resolution)
Normalised pixel values to [0, 1]
Converted grayscale CT slices to 3-channel format for ViT compatibility

Labelling
Weak supervision using lung segmentation masks: lung area ratio computed per slice; slices with ratio < 0.35 labelled as abnormal (1), otherwise normal (0).
Model

Architecture: google/vit-base-patch16-224 (pre-trained on ImageNet-21k)
Fine-tuning: Classifier head reset to 2 output classes; full model fine-tuned
Optimiser: Adam (lr = 2e-5)
Loss: CrossEntropyLoss
Epochs: 3
Batch size: 16
Hardware: Google Colab (GPU)

Functional lung capacity estimation
Post-classification, functional lung capacity is estimated by comparing segmented lung pixel area against the number of abnormal (tumour-affected) predictions — providing a clinically relevant output alongside the binary classification.

Results
MetricValueTest accuracy95.12%Validation accuracy95.0%Training loss (epoch 1 → 3)0.171 → 0.099 → 0.044Abnormal class — precision0.95Abnormal class — recall1.00Abnormal class — F1-score0.97Weighted F1-score0.93

Note: The normal class had only 2 samples in the test set (vs 39 abnormal), reflecting the class imbalance in the dataset. Weighted metrics better represent overall model performance.


Tech stack
ToolPurposePython 3.12Core languagePyTorchModel training and inferenceHugging Face TransformersViT (google/vit-base-patch16-224)OpenCVImage preprocessing and mask processingscikit-learnTrain/val/test split, metrics, confusion matrixMatplotlib / PILVisualisationGoogle Colab (GPU)Training environmentKaggle APIDataset download

Repository structure
lung-tumour-detection-vit/
│
├── lung_tumour_detection_notebook.ipynb   # Full notebook with all outputs
├── README.md
└── figures/
    ├── Confusion_Matrix.png               # Test set confusion matrix
    ├── Figure_6_4_ViTPrediction.png       # Sample ViT prediction on abnormal slice
    ├── Figure_6_6_LungCapacity.png        # Lung capacity boxplot: normal vs abnormal
    ├── MaskOverlay.png                    # CT slice with segmentation mask overlay
    ├── Normal.png                         # Sample normal CT slice
    └── Abnormal.png                       # Sample abnormal CT slice

How to run

Open lung_tumour_detection_notebook.ipynb in Google Colab
Mount your Google Drive
Set up your Kaggle API key (kaggle.json) in /content/
Run all cells sequentially

The notebook will download the dataset (~1 GB), preprocess images, fine-tune the ViT model, and output evaluation metrics and visualisations.

Key findings

ViT fine-tuned on just 3 epochs achieves 95%+ accuracy on CT lung classification, demonstrating strong transfer learning from ImageNet pre-training
Training loss dropped from 0.171 to 0.044 across 3 epochs, showing fast convergence
The abnormal class (reduced lung volume) was detected with 100% recall — critical in a clinical context where missing a positive case carries high risk
Functional lung capacity estimation integrates seamlessly with the classification output, providing actionable clinical information beyond a binary label


Limitations and future work

Labelling is based on lung area ratio (weak supervision) rather than radiologist-annotated tumour masks — a fully labelled dataset would improve precision for the normal class
Test set class imbalance (2 normal vs 39 abnormal) limits evaluation of normal-class performance
Future work: Grad-CAM attention visualisation to highlight regions driving ViT predictions; multi-class extension (tumour type/severity); larger dataset validation


Author
Ashit Prinston Maben
M.Sc. Data Science — Manipal Academy of Higher Education
Supply Chain & Data Science | LinkedIn | Kaggle
