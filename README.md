# AquaVision : AI-Powered Fish Species Detection and Disease Analysis

AquaVision is an AI-powered web application designed to identify fish species and classify fish diseases from uploaded images. It combines deep learning models with a Flask-based interface to provide predictions and maintain prediction history.

## Features

- **Fish Species Detection:** Identifies 24 fish species using an EfficientNetV2-S model.
- **Fish Disease Classification:** Classifies images into Bacterial, Fungal, and Healthy categories using MobileNetV2.
- **Image Validation:** Checks uploaded images before prediction.
- **Prediction History:** Stores and displays previous predictions.
- **PDF Reports:** Generates downloadable PDF prediction reports.
- **Web Interface:** Includes Home, About, Upload, History, and Contact pages.

## AI Models and Performance

| Task | Model | Test Accuracy |
|---|---|---:|
| Fish Species Classification | EfficientNetV2-S | 87.45% |
| Fish Disease Classification | MobileNetV2 | 97.81% |

### Fish Species Classes

Bangus, Barb, Carp, Catfish, Eel, Fourfinger Threadfin, Glass Perchlet, Goby, Gold Fish, Gourami, Green Spouted Puffer, Jaguar Gapote, Janitor Fish, Knifefish, Long-Snouted, Mosquito Fish, Mudfish, Mullet, Pangasius, Perch, Scat Fish, Snakehead, Tenpounder, and Tilapia.

### Fish Disease Classes

- Bacterial
- Fungal
- Healthy

*Accuracy values are taken from the models' recorded test reports.*


## Download Trained Models

The trained AI models are hosted on Google Drive because of their large file sizes.

Download both models and place them inside the project's `models/` directory.

| Model | File | Download |
|---|---|---|
| Fish Species Classification | `species_classifier (1).h5` | [Download Species Model](https://drive.google.com/file/d/1tD7z-HnTRCKgLBHZsNFK63kOA7WRZIXM/view?usp=share_link) |
| Fish Disease Classification | `final_disease_model_clean.h5` | [Download Disease Model](https://drive.google.com/file/d/1jXNpXvzEqsZu8gPs92d76B8tNH1ueqGM/view?usp=share_link) |

**Important:** Both model files must be downloaded before running the application.

## Technology Stack

- **Programming Language:** Python
- **Backend:** Flask
- **Deep Learning:** TensorFlow, Keras
- **Models:** EfficientNetV2-S, MobileNetV2
- **Image Processing:** OpenCV, Pillow
- **Data Processing:** NumPy, Pandas, Scikit-learn
- **PDF Generation:** WeasyPrint
- **Database:** SQLite
- **Frontend:** HTML, CSS, JavaScript

## Project Structure

```text
AquaVision/
│
├── app.py
├── database.py
├── data_preprocessing.py
├── disease_info.py
├── species_info.py
├── train_model.py
├── train_species_model.py
├── requirements.txt
├── .gitignore
├── .gitattributes
│
├── models/
│   ├── final_disease_model_clean.h5
│   ├── species_classifier (1).h5
│   ├── class_indices.npy
│   ├── species_indices (1).npy
│   ├── final_training_report.json
│   └── species_training_report.json
│
├── templates/
│   └── HTML templates and website images
│
└── screenshots/
    └── Application screenshots
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd major_project
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the environment

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Install Git LFS

The trained `.h5` model files are stored using Git Large File Storage (LFS).

Install Git LFS from https://git-lfs.com/ and run:

```bash
git lfs install
git lfs pull
```

### 6. Run the application

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5001
```

**Note:** The application uses trained model files stored in the `models/` directory. WeasyPrint may also require platform-specific system libraries. On macOS with Homebrew, install them using:

```bash
brew install pango glib libffi
```

## Screenshots

### Home Page
![AquaVision Home](screenshots/home.PNG)

### Upload Page
![Upload Page](screenshots/upload.PNG)

### Fish Species Prediction
![Fish Species Prediction](screenshots/gourami.PNG)

### Disease Prediction
![Disease Prediction](screenshots/bac.PNG)

### Prediction History
![Prediction History](screenshots/hitory.PNG)

### About Page
![About Page](screenshots/about.PNG)

## Future Improvements

- Expand fish disease categories.
- Improve model performance with additional training data.
- Add more fish species.
- Enhance prediction explanations and user experience.

## Author

**Ankitha Madhyastha**

Developed as an AI and Machine Learning project.

