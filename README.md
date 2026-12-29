# Eshara

**Arabic Sign Language recognition and avatar system.** Eshara reads a signed gesture and returns Arabic text, and it can also render Arabic glosses back as a 3D signing avatar.

Graduation project, Faculty of Computers and Artificial Intelligence, Beni Suef University.

| | |
| --- | --- |
| Live demo (sign to text) | https://huggingface.co/spaces/NadaHaimn/arabic-sign-to-text |
| Training and inference code | https://github.com/NadaHaimn/sign-to-text |
| Avatar renderer | https://github.com/NadaHaimn/text-to-avatar |
| Reported test accuracy | 99.55% top-1 over 112 signs |
| Stack | PyTorch, TensorFlow/Keras, MediaPipe, OpenCV, FastAPI, Gradio, Docker |
| License | Apache-2.0 |

This repository holds the project documentation. The working code lives in the two repositories linked above.

## What it does

**Sign to text.** A short video of a signer, recorded in the browser or uploaded, is converted to a sequence of body and hand keypoints, and a sequence classifier predicts which Arabic sign was performed, with a confidence score. The demo accepts a webcam recording or an uploaded clip and returns the predicted Arabic gloss.

**Text to avatar.** The gloss sequence is rendered as a 3D signing avatar driven by SiGML, so the same system can also produce sign language output instead of reading it.

The recognition side covers 112 Arabic signs: greetings and everyday phrases, household objects and rooms, and religious vocabulary. The full label set is in [`label_map_arabic.json`](https://github.com/NadaHaimn/sign-to-text/blob/main/label_map_arabic.json).

## Pipeline

```mermaid
flowchart LR
    A[Video input<br/>upload or webcam] --> B[Frame sampling<br/>OpenCV]
    B --> C[MediaPipe Tasks<br/>pose + hand landmarks]
    C --> D[Normalization<br/>shoulder and wrist centering]
    D --> E[Resample to 48 steps<br/>225 features per frame]
    E --> F[Conv1D + BiLSTM<br/>+ multi-head attention]
    F --> G[Arabic gloss<br/>+ confidence]
    G --> H[Gloss sequence]
    H --> I[SiGML]
    I --> J[CWASA 3D avatar<br/>WebGL]
```

1. **Frame sampling.** OpenCV reads the video, samples every 8th frame up to 12 frames, and caps the longest side of each frame at 320 px before inference.
2. **Landmark extraction.** Two MediaPipe Tasks models run on each sampled frame: `HandLandmarker` with up to 2 hands, and the lite `PoseLandmarker` with 1 pose. Left and right hands are separated by MediaPipe's handedness output.
3. **Normalization.** The 33 pose landmarks are centered on the shoulder midpoint and scaled by shoulder width, falling back to the nose when the shoulders are not visible. Each hand's 21 landmarks are centered on the wrist and scaled by the palm reference landmark, which makes the hand features translation and scale invariant.
4. **Sequence.** The per-frame features are resampled to a fixed 48 timesteps by linear interpolation, so clips of different lengths and frame rates share one input shape. Each frame is a 225-dimensional vector: 33 pose plus 21 left hand plus 21 right hand landmarks, each with x, y and z.
5. **Classification.** A 112-class sequence model returns a gloss and a confidence. The served model is a Keras network stored at `data/best_arabic_sign_model.keras`, loaded once at API startup.
6. **Avatar.** A gloss sequence is encoded as SiGML and played by a CWASA WebGL signing avatar.

## Model architecture

The sequence classifier in the training notebook (`pytorch_notebook.ipynb`):

| Stage | Details |
| --- | --- |
| Input | 48 timesteps x 225 keypoint features |
| Conv block 1 | Conv1d 225 to 128, kernel 3, padding 1, BatchNorm, SiLU, dropout 0.2 |
| Conv block 2 | Conv1d 128 to 128, kernel 5, padding 2, BatchNorm, SiLU, dropout 0.2 |
| BiLSTM 1 | 128 to 128 per direction, 256 output, dropout 0.25 |
| BiLSTM 2 | 256 to 128 per direction, 256 output, dropout 0.25 |
| Attention | 4-head self-attention, embedding 256, dropout 0.1, residual connection and LayerNorm |
| Pooling | Global average and global max, concatenated to 512 |
| Head | Linear 512 to 256, BatchNorm, SiLU, dropout 0.35; Linear 256 to 128, SiLU, dropout 0.25; Linear 128 to 112 classes |

The convolution stack picks up local motion patterns across neighbouring frames, the two bidirectional LSTMs model the sequence in both directions, and the attention layer lets the classifier weight the frames that carry the sign rather than averaging over the whole clip.

## Training

| Setting | Value |
| --- | --- |
| Loss | Cross-entropy with balanced class weights |
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-4 |
| Batch size | 32 |
| Epochs | Up to 80, early stopping with patience 12 on validation accuracy |
| Validation | 20% of the training set, stratified by class |
| Seed | 42, for Python, NumPy and PyTorch |

## Dataset

- **KArSL-502**, the Arabic Sign Language dataset, used in its pre-extracted keypoint form: per signer, per split (`train`, `test`) and per sign ID, three `.npy` arrays holding pose, left hand and right hand landmarks.
- **112 signs**, KArSL-502 sign IDs 0289 to 0400, from signers 01 and 02.
- The class index to Arabic gloss mapping is written out as `label_map_arabic.json` when training finishes.

## Evaluation protocol and results

- Training clips come from the `train` split and test clips from the `test` split, for signers 01 and 02.
- 20% of the training set is held out for validation and used for checkpoint selection and early stopping.
- The reported metric is top-1 accuracy on the test split, alongside per-class precision, recall and F1 from scikit-learn's classification report and a confusion matrix.

**Result: 99.55% top-1 accuracy on the held-out test split.**

The test clips come from the same two signers as the training clips, so this number measures accuracy on held-out recordings of known signers, not generalization to a new signer. Read it that way, and treat signer-independent evaluation as the open question below.

## Repositories

| Repository | Contents |
| --- | --- |
| [`Eshara`](https://github.com/NadaHaimn/Eshara) | This overview, project documentation, license |
| [`sign-to-text`](https://github.com/NadaHaimn/sign-to-text) | Training notebook, FastAPI service, Gradio app, trained Keras weights, label map, Dockerfile |
| [`text-to-avatar`](https://github.com/NadaHaimn/text-to-avatar) | CWASA avatar renderer and SiGML sign data used by the avatar branch |

## How to run it

### Use the hosted demo

Open https://huggingface.co/spaces/NadaHaimn/arabic-sign-to-text, upload or record a short clip, and press Predict. Nothing to install. The Space runs the Gradio app on a ZeroGPU worker with the model on CPU.

### Run the FastAPI service locally

```bash
git clone https://github.com/NadaHaimn/sign-to-text
cd sign-to-text
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

The trained Keras model and the label map are already in `data/`, so no extra download is needed. The MediaPipe task files are fetched on first startup if they are missing. Then send a video:

```bash
curl -X POST http://localhost:8000/predict -F "file=@sign.mp4"
```

The response is JSON:

```json
{"label": "<predicted Arabic gloss>", "score": 0.0}
```

`score` is the model's confidence for the predicted class. The API also serves `/docs` for an interactive OpenAPI page.

### Run the Gradio app

```bash
git clone https://huggingface.co/spaces/NadaHaimn/arabic-sign-to-text
cd arabic-sign-to-text
pip install -r requirements.txt
python app.py
```

The Gradio app adds webcam recording next to upload, and returns the predicted sign, the confidence and the raw model output.

### Docker

```bash
docker build -t eshara-sign-to-text .
docker run -p 8000:8000 eshara-sign-to-text
```

The image is `python:3.11-slim` with the OpenGL and X11 libraries MediaPipe needs, TensorFlow pinned to 2.16.1.

## Notes and open work

- **Signer-independent evaluation.** Training and test clips come from the same signers. A leave-one-signer-out split is the next measurement to run, and the accuracy figure should be read as within-signer until it exists.
- **Scope of the classifier.** The project uses the KArSL-502 dataset; the trained model classifies 112 of its signs, not all 502.
- **Two model paths.** The notebook trains and saves the PyTorch model described above. The demo serves a Keras model with the same 48 x 225 input shape; the Keras model definition is not in this repository, so the two paths should be kept in sync by hand.
- **Continuous signing.** Recognition works on a single isolated sign per clip. Continuous sentence-level signing needs a segmentation step and a sequence decoder, which this project does not include.

## License and credits

The Eshara repository is Apache-2.0. The component repositories carry their own licenses: check `sign-to-text` and `text-to-avatar` before reuse. The avatar renderer is built on the CWASA signing avatar system and a SiGML lexicon from an open source Algerian Sign Language avatar project, whose contributors and license are credited in `text-to-avatar`. Sign data comes from the KArSL-502 Arabic Sign Language dataset. Landmark extraction uses MediaPipe Tasks.
