SwinANA
Automated ANA Pattern Analysis System

SwinANA is a deep learning-based software framework for automated Antinuclear Antibody (ANA) pattern classification from indirect immunofluorescence (IIF) HEp-2 cell images.

The system combines local fluorescence texture features from DenseNet121 with global cellular morphology representations from a Swin Transformer backbone. Feature fusion is performed using a Fluorescence Attention Module (FAM), enabling adaptive integration of complementary information for robust ANA pattern recognition.

Key Features
Swin Transformer branch for global feature extraction
DenseNet121 branch for local fluorescence texture analysis
Fluorescence Attention Module (FAM)
CLAHE-based fluorescence enhancement
EigenCAM explainability visualization
Multi-instance image analysis
PDF report generation
Save visualization outputs
Modern desktop GUI (PySide6)
Windows executable support
Architecture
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
Supported ANA Classes
Cytoplasmic
Cytoplasmic Speckled
DFS
Mitotic
Negative
Nuclear Speckled + Cytoplasmic
Nuclear Homogeneous
Nuclear Homogeneous + Nuclear Speckled
Nuclear Speckled
Nucleolar
Cytoplasmic + Nuclear Homogeneous
GUI Features
Add multiple instances
Add 1–20 images per instance
Instance-level prediction
Confidence score visualization
Probability distribution display
CLAHE visualization
Swin EigenCAM visualization
DenseNet EigenCAM visualization
PDF report generation
Save analysis images
Installation
Clone Repository
git clone https://github.com/YOUR_USERNAME/SwinANA.git
cd SwinANA
Create Environment
python -m venv venv
Activate Environment

Windows

venv\Scripts\activate
Install Dependencies
pip install -r requirements.txt
Run Application
python main.py
Build Executable
pyinstaller ^
--clean ^
--noconfirm ^
--onefile ^
--windowed ^
--icon=assets\app_icon.ico ^
--add-data "assets;assets" ^
--add-data "models;models" ^
main.py
Technology Stack
Python
PyTorch
timm
OpenCV
NumPy
PIL
PySide6
ReportLab
Project Information

Developed at:

Indian Institute of Information Technology Kalyani (IIIT Kalyani)

Funding Support:

Department of Science & Technology and Biotechnology (DSTBT), Government of West Bengal

License

MIT License

Citation

If you use SwinANA in academic work, please cite the associated publication when available.
