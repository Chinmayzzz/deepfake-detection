# Deepfake Detection

**Upload a photo or a video and find out whether the face in it is real or AI-generated.**

B.Tech final-year major project (Computer Science, Delhi Technological University, 2024–25), built by a team of three. A full-stack web app: a custom convolutional neural network trained with TensorFlow, served by a FastAPI backend, with a React and Tailwind CSS frontend.

<img src="client/public/df4.png" width="420"/> <img src="client/public/df3.png" width="420"/>

## How it works

1. **Upload.** The React app sends the image or video to the FastAPI server (`/predictImage` or `/predictVideo`).
2. **Find the face.** OpenCV's Haar cascade detector locates the face, crops it with a margin and resizes it to the model's input size.
3. **Classify.** The CNN labels the face as real or AI-generated.
4. **Videos.** Every third frame is checked; frames with no face are skipped, and the video is flagged as a deepfake if any checked frame is classified as fake.

<img src="client/public/pipeline.png"/>

## Model

We designed our own network rather than using transfer learning (InceptionV3 was tried and dropped).

- 10 layers with weights (6 convolutional, 4 dense), **653,314 parameters**.
- The first convolutional layers use 64 filters with 5×5 kernels and max-pooling; the later ones use fewer filters with a dilation rate of 2 for a wider field of view.
- Dropout of 0.5 in the dense layers is the only regularisation; sigmoid output over two classes (real, fake).
- Trained on Kaggle: 3,000 real faces from FFHQ and 3,000 StyleGAN faces from *thispersondoesnotexist*, split 80/20 into 4,800 training and 1,200 validation images, 100 epochs, batch size 32, best checkpoint kept by validation accuracy.

<img src="client/public/model_structure.png"/>

## Results

On the 1,200 held-out validation images (training run in `training.ipynb`):

| Metric | Score |
|---|---|
| Accuracy | 99.0% |
| Precision | 99.2% |
| Recall | 98.9% |

Confusion matrix: 602 true positives, 586 true negatives, 7 false positives, 5 false negatives.

<img src="client/public/confusion_matrix.png" width="300"/> <img src="client/public/ROC.png" width="420"/>

<img src="client/public/logs.png"/>

**Limits.** The model learned to separate real photos from one family of GAN-generated faces. Faces from newer generators (diffusion models) or face-swap videos are a different problem, and results on them will be less reliable. The deployed model (`models/deepfake2.keras`) is a later version of the same architecture with 224×224 input; the scores above come from the run recorded in the notebook.

## Architecture

<img src="client/public/application_architecture.png"/>

| Part | Technology |
|---|---|
| Model | TensorFlow / Keras, trained in a Kaggle notebook |
| Face detection | OpenCV Haar cascade |
| API | FastAPI with Uvicorn (Gunicorn `Procfile` for deployment) |
| Frontend | React (Vite), Tailwind CSS, React Toastify |

## Run it locally

Requires Python 3.10+ and Node.js 18+.

```bash
git clone https://github.com/Chinmayzzz/deepfake-detection.git
cd deepfake-detection

# Backend (port 8000)
python -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\Activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Frontend (port 5173), in a second terminal
cd client
npm install
npm run dev
```

Open http://localhost:5173 and upload an image or a video.

## Repository layout

```
deepfake-detection/
├── app.py              # FastAPI server: /predictImage and /predictVideo
├── features.py         # Face cropping (OpenCV) and image/video classification
├── training.ipynb      # Data preparation, model, training and evaluation
├── models/
│   └── deepfake2.keras # Trained model used by the API
├── client/             # React + Vite + Tailwind frontend
│   ├── src/App.jsx
│   └── public/         # Screenshots and diagrams used in this README
├── requirements.txt
└── Procfile            # Gunicorn start command for deployment
```

## Screenshots

<img src="client/public/df1.png" width="420"/> <img src="client/public/df2.png" width="420"/>
<img src="client/public/df5.png" width="420"/>
