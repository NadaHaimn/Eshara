# 🤟 Eshara — Bidirectional Arabic Sign Language AI System

[![Live Sign-to-Text Demo](https://img.shields.io/badge/🤗_HF_Space-arabic--sign--to--text-FFD21E?style=for-the-badge)](https://huggingface.co/spaces/NadaHaimn/arabic-sign-to-text)

Bidirectional Arabic Sign Language (**ArSL**) translation system combining pose/hand keypoint sequence modeling, LoRA fine-tuned **mT5-small** gloss-to-Arabic translation, and a **Gradio** web interface.

## Repository Contents

- [`app.py`](app.py) — Gradio web demo for MediaPipe Pose + Hand landmark extraction and Arabic gloss preprocessing.
- [`notebooks/ArSL_Gloss_to_Arabic_mT5_LoRA.ipynb`](notebooks/ArSL_Gloss_to_Arabic_mT5_LoRA.ipynb) — Parameter-efficient LoRA fine-tuning of `mT5-small` for ArSL gloss-to-Arabic sentence generation.
- [`notebooks/ArSL_MediaPipe_ControlNet_Pose_Sequence.ipynb`](notebooks/ArSL_MediaPipe_ControlNet_Pose_Sequence.ipynb) — Frame sequence loader and MediaPipe Pose + Hands `(T, 133, 3)` keypoint extractor with Savitzky-Golay smoothing.
- **Standalone Sign-to-Text Video Demo:** [NadaHaimn/sign-to-text](https://github.com/NadaHaimn/sign-to-text) | [Live HF Space](https://huggingface.co/spaces/NadaHaimn/arabic-sign-to-text)

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```
