# MUSA- Multimodal Survival Analysis of Glioblastoma Using Novel Deep Learning-Based Feature Extraction on H\&E Slides and RNA Sequences

A collection of essential scripts for our research project, excluding raw data preprocessing steps for RNA sequence data (from FASTA files to RNA isoform sequences). This repository contains scripts for training, feature extraction, and evaluating survival models on different data modalities (image, sequence, and tabular), as well as a Jupyter Notebook for the MoNuSeg 2018 nuclei segmentation task.

---

## Overview

This folder contains essential scripts for our research on survival model training and nuclei segmentation. These scripts showcase:

0. **Image Segmentation** using the MoNuSeg 2018 dataset for nuclei segmentation. (https://monuseg.grand-challenge.org/Data/)
1. **Image-based analysis** using the MoNuSeg 2018 dataset for nuclei segmentation.
2. **Sequence-based analysis**, though the raw sequence preprocessing from FASTA to RNA isoform sequences is not included here.  
3. **Tabular data analysis** with a survival prediction context.

---

## Folder Structure

Here is an outline of the key files and directories:

.
├── Net.py
├── loss.py
├── train.py
├── Preprocess.py
├── image_train.py
├── sequence_train.py
├── tabular_train.py
├── image_extract.py
├── sequence_extract.py
├── tabular_extract.py
├── segmentation_notebook.ipynb
└── README.md

- **Net.py**: Defines the MUSA neural network architectures.  
- **loss.py**: Contains various loss function implementations.  
- **train.py**: Houses core training loops and evaluation metrics.  
- **Preprocess.py**: Defines dataset objects (e.g., PyTorch Datasets) and other data-related utilities. *(Note that this is NOT raw data preprocessing.)*  
- **image_train.py, sequence_train.py, tabular_train.py**: Main training scripts for each data modality (image-based, sequence-based, and tabular data). Each script corresponds to building a single survival model for its domain.  
- **image_extract.py, sequence_extract.py, tabular_extract.py**: Scripts to transform the raw inputs into feature representations for each modality. These scripts request a k-fold indices file to ensure a correct split for training/validation to prevent data leakage.  
- **segmentation_notebook.ipynb**: A Jupyter Notebook demonstrating the image segmentation task on the MoNuSeg 2018 testing dataset for nuclei segmentation.

---

## Jupyter Notebook: MoNuSeg 2018

The file `segmentation_notebook.ipynb` demonstrates the image segmentation workflow on the **MoNuSeg 2018** dataset. It contains examples of:

- Loading and visualizing images.  
- Applying segmentation models.  
- Visualizing segmentation results.  
- Basic evaluation metrics on the test set and scores.  
- Some further experiments with different structures.

---

## Utility Python Files

1. **Net.py**: Houses the MUSA neural net structures (or other relevant neural network architectures).  
2. **loss.py**: Implements custom loss functions relevant to survival analysis.  
3. **train.py**: Includes training loops and evaluation metrics; can be referenced by other training scripts.  
4. **Preprocess.py**: Handles dataset definitions, transformations, and essential data pipeline steps (excluding raw data preprocessing).

---

## Main Training Scripts

We have three main training scripts, each dedicated to one modality:

1. **image_train.py**: Trains a survival model using image data.  
2. **sequence_train.py**: Trains a survival model using sequence data (uses preprocessed sequences).  
3. **tabular_train.py**: Trains a survival model using tabular data.

Each script can be run independently.

---

## Feature Extraction Scripts

The following scripts transform respective inputs into feature representations:

1. **image_extract.py**: Extracts image features, likely by performing inference on a trained model or specialized feature extraction pipeline.  
2. **sequence_extract.py**: Extracts sequence-based features from preprocessed RNA sequences, using k-fold indices to ensure no data leakage.  
3. **tabular_extract.py**: Extracts tabular features, again using k-fold indices to avoid improper mixing of training and testing data.
