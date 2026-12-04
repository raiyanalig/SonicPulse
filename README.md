# SonicPulse 🔊
### AI-Powered Environmental Sound Recognition for Accessibility

SonicPulse is an experimental web application that uses deep learning to recognize environmental sounds and help users become more aware of important sounds in their surroundings.

The project combines **Google's YAMNet audio feature extractor** with a custom-trained neural network classifier. Its goal is to make environmental sound information more accessible through a visual, browser-based interface.

> **Project status:** Active development. The Python training pipeline and TensorFlow Lite model exports have been developed and verified. Browser-based model inference is currently being integrated and tested.

---

## 🎯 Project Objectives

- Recognize common environmental sounds using deep learning.
- Convert audio into meaningful numerical representations.
- Classify audio into 50 environmental sound categories.
- Provide an accessible visual interface for sound awareness.
- Run machine-learning inference locally in the browser using LiteRT.
- Build a foundation for personalized sound alerts and accessibility features.

## ✨ Features and Components

### Audio Processing
- Microphone access through the Web Audio API.
- Audio capture using an AudioWorklet processor.
- Audio preprocessing and resampling.
- Audio level visualization.
- Mono audio processing at 16 kHz for the model pipeline.

### Machine Learning
- Pretrained YAMNet feature extractor.
- 1,024-dimensional audio embeddings.
- Custom SonicPulse V2 neural network classifier.
- 50 environmental sound categories.
- TensorFlow Lite model export.
- Python-based model evaluation and validation.

### Browser Application
- Vite-based frontend.
- JavaScript audio processing modules.
- LiteRT.js WebAssembly runtime integration.
- Browser-side model loading and inference pipeline under development.

---

## 🧠 Machine Learning Architecture

SonicPulse uses a two-stage deep-learning architecture.

```text
          Microphone Audio
                 |
                 v
       Audio Preprocessing
          Mono / 16 kHz
                 |
                 v
      5-Second Audio Window
                 |
                 v
       Google YAMNet Model
                 |
                 v
      Frame-Level Embeddings
                 |
                 v
       Mean Aggregation
                 |
                 v
       1,024-Dimensional
            Embedding
                 |
                 v
      SonicPulse V2 Classifier
                 |
                 v
        50 Sound Categories
                 |
                 v
        Recognition Result
```

### Stage 1: YAMNet Feature Extraction

SonicPulse uses the pretrained [Google YAMNet model](https://tfhub.dev/google/yamnet/1) to extract audio features.

The preprocessing pipeline converts audio into:

- Mono audio
- 16,000 Hz sampling rate
- Five-second recordings
- 80,000 floating-point samples

YAMNet generates frame-level audio embeddings. These are mean-pooled to produce a single 1,024-dimensional embedding for each recording.

The exported browser model is:

`public/models/yamnet_embedding_extractor.tflite`

### Stage 2: Custom SonicPulse V2 Classifier

A custom neural network is trained using YAMNet embeddings extracted from ESC-50.

The V2 classifier consists of:

- Normalization layer
- Dense layer with 128 neurons and ReLU activation
- Dropout regularization
- Dense layer with 64 neurons and ReLU activation
- Dropout regularization
- Final Dense layer with 50 outputs and softmax activation

The classifier predicts one of 50 environmental sound categories.

The exported model is:

`public/models/sonicpulse_classifier_v2.tflite`

---

## 📊 Dataset

SonicPulse uses the [ESC-50 Environmental Sound Classification Dataset](https://github.com/karolpiczak/ESC-50).

Dataset characteristics:

| Property | Value |
|---|---:|
| Audio recordings | 2,000 |
| Sound categories | 50 |
| Recordings per category | 40 |
| Duration per recording | 5 seconds |
| Sampling rate in original files | 44.1 kHz |
| Dataset folds | 5 |

### Dataset Splitting

The project uses the official ESC-50 folds:

| Split | Folds | Recordings |
|---|---|---:|
| Training | 1, 2, 3 | 1,200 |
| Validation | 4 | 400 |
| Test | 5 | 400 |

The V2 model was trained using the training folds and selected using validation performance.

### Dataset License

ESC-50 is distributed under the Creative Commons Attribution-NonCommercial license (CC BY-NC 3.0). The ESC-10 subset has a separate CC BY license.

The full dataset is not included in this repository. Users should obtain it from the official source and follow its licensing and individual clip attribution requirements.

Dataset source: https://github.com/karolpiczak/ESC-50

---

## 📈 Model Validation Results


The SonicPulse V2 candidate achieved the following results on the ESC-50 validation fold:

| Metric | V2 Result |
|---|---:|
| Validation Accuracy | 85.75% |
| Macro Precision | 87.94% |
| Macro Recall | 85.75% |
| Macro F1 Score | 85.41% |
| Validation Recordings | 400 |

## Confusion Matrix
![Uploading esc50_confusion_matrix.png…]()


These figures represent validation performance on ESC-50, not guaranteed real-world microphone recognition accuracy.

The model still requires broader testing with real-world recordings and different acoustic environments.

**Important:** The V2 classifier's final held-out test performance has not yet been established in this project report.

---

## 🛠️ Technology Stack

### Frontend
- HTML5
- CSS3
- JavaScript
- Vite
- Web Audio API
- AudioWorklet

### Machine Learning
- Python 3.11
- TensorFlow
- TensorFlow Hub
- TensorFlow Lite
- NumPy
- Librosa
- LiteRT.js

### Development Tools
- Visual Studio Code
- Git
- GitHub
- PowerShell

---

## 📁 Project Structure

```text
SonicPulse/
│
├── public/
│   ├── models/
│   │   ├── yamnet_embedding_extractor.tflite
│   │   ├── yamnet_embedding_metadata.json
│   │   ├── sonicpulse_classifier_v2.tflite
│   │   ├── sonicpulse_classifier_v2_labels.json
│   │   └── sonicpulse_classifier_v2_metadata.json
│   │
│   ├── litert-wasm/
│   └── worklets/
│       └── pcm-capture-processor.js
│
├── src/
│   ├── audio/
│   │   ├── audioCapture.js
│   │   ├── audioProcessor.js
│   │   ├── audioSession.js
│   │   ├── audioVisualizer.js
│   │   └── audioWorkletManager.js
│   │
│   ├── ml/
│   │   ├── liteRtRuntime.js
│   │   ├── modelInference.js
│   │   ├── soundClassifier.js
│   │   ├── soundRecognitionEngine.js
│   │   ├── temporalSoundDetector.js
│   │   └── yamnetLoader.js
│   │
│   ├── main.js
│   └── style.css
│
├── training/
│   ├── data/                  # Local dataset and embeddings
│   ├── artifacts/              # Local training outputs
│   ├── dataset_loader.py
│   ├── audio_preprocessing.py
│   ├── feature_extraction.py
│   ├── train_model.py
│   ├── train_model_experiment.py
│   ├── evaluate_model.py
│   ├── analyze_validation_errors.py
│   ├── compare_validation_models.py
│   ├── export_model.py
│   └── export_yamnet_embeddings.py
│
├── evaluation/
├── notebooks/
│
├── index.html
├── package.json
├── package-lock.json
├── requirements.txt
├── .gitignore
└── README.md
```

Generated datasets, intermediate training artifacts, and Python environments are kept out of the public repository.

---

## 🚀 Getting Started

### Prerequisites

Install the following:

- Node.js and npm
- Python 3.11
- Git
- Visual Studio Code (recommended)

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd SonicPulse
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual GitHub repository URL.

### 2. Install JavaScript Dependencies

```bash
npm install
```

### 3. Create a Python Virtual Environment

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Python Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Run the Development Server

```powershell
npm run dev
```

Open the local URL shown by Vite in your browser.

Microphone access requires browser permission.

### 6. Build for Production

```powershell
npm run build
```

The production build is generated in the `dist/` directory.

---

## 🧪 Model Training and Export

The Python training pipeline is maintained separately from browser inference.

### Dataset Preparation

Obtain ESC-50 from its official repository:

https://github.com/karolpiczak/ESC-50

Place the extracted dataset at:

```text
training/data/ESC-50/
```

The expected dataset structure includes:

```text
training/data/ESC-50/
├── audio/
└── meta/
    └── esc50.csv
```

### Feature Extraction and Training

The main development scripts include:

```powershell
python .\training\dataset_loader.py
python .\training\feature_extraction.py
python .\training\train_model_experiment.py
```

### Model Export

Export the YAMNet embedding extractor:

```powershell
python .\training\export_yamnet_embeddings.py
```

Export the custom classifier:

```powershell
python .\training\export_model.py
```

The exported deployment models are placed in `public/models/`.

---

## 🔒 Privacy and Safety

SonicPulse is designed around browser-based audio processing and local model inference.

- Microphone access requires explicit browser permission.
- Do not record or distribute another person's audio without appropriate consent.
- Avoid committing personal recordings or private datasets.
- The application is an experimental accessibility prototype, not a certified safety-monitoring system.
- Sound predictions may be incorrect, especially in noisy or unfamiliar environments.

SonicPulse should not replace alarms, emergency warning devices, or human judgment.

---

## 🗺️ Development Roadmap

- [x] Vite frontend project setup
- [x] Microphone capture modules
- [x] AudioWorklet processing
- [x] Python audio preprocessing pipeline
- [x] ESC-50 dataset preparation
- [x] YAMNet embedding extraction
- [x] Baseline classifier training and evaluation
- [x] SonicPulse V2 classifier experiment
- [x] TensorFlow Lite classifier export
- [x] TensorFlow Lite YAMNet embedding extractor export
- [x] Python-to-TFLite parity verification
- [x] LiteRT.js runtime asset preparation
- [x] Browser model loading
- [ ] Complete browser inference verification
- [ ] Connect model predictions to the live microphone interface
- [ ] Test recognition with real-world audio
- [ ] Improve confidence handling and temporal prediction stability
- [ ] Refine accessibility-focused alerts
- [ ] Complete broader usability testing

---

## 📚 References

1. Piczak, K. J. (2015). *ESC: Dataset for Environmental Sound Classification*. ACM International Conference on Multimedia.  
   https://doi.org/10.1145/2733373.2806390

2. Google Research. *YAMNet: A Neural Network for Environmental Sound Classification*.  
   https://github.com/tensorflow/models/tree/master/research/audioset/yamnet

3. ESC-50 Dataset Repository.  
   https://github.com/karolpiczak/ESC-50

4. TensorFlow Documentation.  
   https://www.tensorflow.org/

5. LiteRT Documentation.  
   https://ai.google.dev/edge/litert

---

## 👩‍💻 Project

**SonicPulse**  
AI-powered environmental sound recognition for accessibility.

Built using Python, TensorFlow, JavaScript, and browser-based machine learning technologies.
