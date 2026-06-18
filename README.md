# SwinANA

## Automated ANA Pattern Analysis System

SwinANA is a deep learning-based software framework for automated Antinuclear Antibody (ANA) pattern classification from indirect immunofluorescence (IIF) HEp-2 cell images.

The framework combines the local fluorescence texture extraction capability of DenseNet121 with the global feature representation power of a Swin Transformer. An adaptive Fluorescence Attention Module (FAM) fuses both feature streams for robust ANA pattern recognition and classification.

---

## Features

* Swin Transformer branch for global morphology analysis
* DenseNet121 branch for local fluorescence texture extraction
* Fluorescence Attention Module (FAM) for adaptive feature fusion
* CLAHE-based fluorescence enhancement
* EigenCAM explainability visualization
* Multi-instance image analysis (1–20 images per instance)
* Interactive desktop GUI using PySide6
* PDF report generation
* Image export functionality
* Windows executable support

---

## Architecture

```text
Input Image
     │
     ▼
CLAHE Enhancement
     │
 ┌───────────────┬───────────────┐
 ▼               ▼
DenseNet121    Swin Transformer
(Local)        (Global)
 ▼               ▼
512-D         512-D
Embedding     Embedding
 └───────┬───────┘
         ▼
 Fluorescence
 Attention Module
         ▼
 Feature Fusion
         ▼
 Classification Head
         ▼
 ANA Pattern Prediction
```

## Supported ANA Classes

* Cytoplasmic
* Cytoplasmic Speckled
* DFS
* Mitotic
* Negative
* Nuclear Speckled + Cytoplasmic
* Nuclear Homogeneous
* Nuclear Homogeneous + Nuclear Speckled
* Nuclear Speckled
* Nucleolar
* Cytoplasmic + Nuclear Homogeneous

---

## GUI Capabilities

* Add multiple patient/sample instances
* Add 1–20 images per instance
* Instance-level prediction
* Confidence score visualization
* Probability distribution display
* Original image visualization
* CLAHE-enhanced image visualization
* Swin Transformer EigenCAM visualization
* DenseNet EigenCAM visualization
* PDF report generation
* Save visualization outputs

---

## Installation

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/SwinANA.git
cd SwinANA
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Application

```bash
python main.py
```

---

## Build Windows Executable

```bash
pyinstaller ^
--clean ^
--noconfirm ^
--onefile ^
--windowed ^
--icon=assets\app_icon.ico ^
--add-data "assets;assets" ^
--add-data "models;models" ^
main.py
```

---

## Technology Stack

* Python
* PyTorch
* timm
* OpenCV
* NumPy
* Pillow
* PySide6
* ReportLab

---

## Project Structure

```text
SwinANA/

├── assets/
│   ├── logo.png
│   ├── splash.png
│   └── app_icon.ico
│
├── backend/
│
├── models/
│   └── best_val_swinana_fam.pt
│
├── ui/
│
├── utils/
│   └── resource_path.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

## Research Contributions

* Hybrid CNN-Transformer architecture for ANA pattern classification
* Adaptive Fluorescence Attention Module (FAM)
* Explainable AI using EigenCAM visualization
* Multi-instance prediction framework
* CLAHE-based fluorescence enhancement pipeline

---

## Developed At

Indian Institute of Information Technology Kalyani (IIIT Kalyani)

---

## Funding Support

Department of Science & Technology and Biotechnology (DSTBT)

Government of West Bengal

---

## License

MIT License

---

## Citation

If you use SwinANA in academic research, please cite the associated publication when available.

---

## Version

**SwinANA v1.0**

Initial Public Release
