# 🤟 Eshara — Bidirectional Arabic Sign Language AI System

[![Live Eshara Space](https://img.shields.io/badge/🤗_HF_Space-eshara--arsl-22D3EE?style=for-the-badge)](https://huggingface.co/spaces/NadaHaimn/eshara-arsl)
[![Live Sign-to-Text Demo](https://img.shields.io/badge/🤗_HF_Space-arabic--sign--to--text-FFD21E?style=for-the-badge)](https://huggingface.co/spaces/NadaHaimn/arabic-sign-to-text)

Bidirectional Arabic Sign Language (**ArSL**) translation system combining MediaPipe pose/hand keypoint sequence modeling, LoRA fine-tuned **mT5-small** gloss-to-Arabic translation, and a **Gradio** web interface (ZeroGPU-compatible).

## Repository Contents

| File | Description |
| --- | --- |
| [`app.py`](app.py) | Gradio web demo for MediaPipe Pose + Hand landmark extraction and Arabic gloss preprocessing |
| [`requirements.txt`](requirements.txt) & [`packages.txt`](packages.txt) | Validated Python & system dependencies for Hugging Face Spaces and local runs |
| [`notebooks/ArSL_Gloss_to_Arabic_mT5_LoRA.ipynb`](notebooks/ArSL_Gloss_to_Arabic_mT5_LoRA.ipynb) | Parameter-efficient LoRA fine-tuning of `mT5-small` for ArSL gloss-to-Arabic translation |
| [`notebooks/ArSL_MediaPipe_ControlNet_Pose_Sequence.ipynb`](notebooks/ArSL_MediaPipe_ControlNet_Pose_Sequence.ipynb) | Frame sequence loader and MediaPipe Pose + Hands `(T, 133, 3)` keypoint extractor |
| **Standalone Sign-to-Text Video Demo** | [NadaHaimn/sign-to-text](https://github.com/NadaHaimn/sign-to-text) |

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```
