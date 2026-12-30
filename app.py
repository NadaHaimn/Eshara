"""Gradio interface for Eshara — Arabic Sign Language Pose Extraction & Gloss-to-Arabic.

ZeroGPU-compatible for Hugging Face Spaces (lazy-imports MediaPipe inside @spaces.GPU).
"""

import gradio as gr
import numpy as np

try:
    import spaces
except ImportError:
    class _SpacesFallback:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            if fn is None:
                return lambda f: f
            return fn
    spaces = _SpacesFallback()


@spaces.GPU(duration=30)
def extract_pose_preview(image_rgb: np.ndarray | None):
    """Run MediaPipe Pose + Hands landmark detection on a sign language frame."""
    if image_rgb is None:
        return None, "Please upload an image frame."

    import mediapipe as mp

    mp_pose = mp.solutions.pose
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    annotated = image_rgb.copy()
    pose_count = 0
    hand_count = 0

    with mp_pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        pose_res = pose.process(image_rgb)
        if pose_res.pose_landmarks:
            pose_count = len(pose_res.pose_landmarks.landmark)
            mp_drawing.draw_landmarks(annotated, pose_res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    with mp_hands.Hands(static_image_mode=True, max_num_hands=2) as hands:
        hand_res = hands.process(image_rgb)
        if hand_res.multi_hand_landmarks:
            hand_count = len(hand_res.multi_hand_landmarks)
            for hand_lms in hand_res.multi_hand_landmarks:
                mp_drawing.draw_landmarks(annotated, hand_lms, mp_hands.HAND_CONNECTIONS)

    summary = f"Detected {pose_count} pose landmarks and {hand_count} hand(s) ({hand_count * 21} hand keypoints)."
    return annotated, summary


def preview_gloss_normalization(gloss_text: str):
    """Normalize Arabic sign gloss tokens into a clean sequence ready for mT5-LoRA."""
    if not gloss_text.strip():
        return "أدخل رموز لغة الإشارة (Gloss) أولاً."
    tokens = [tok.strip() for tok in gloss_text.replace("،", " ").split() if tok.strip()]
    return " ".join(tokens)


with gr.Blocks(title="Eshara — Arabic Sign Language AI") as demo:
    gr.Markdown(
        """
        # 🤟 Eshara — Bidirectional Arabic Sign Language AI System
        Interactive demo for **MediaPipe Pose + Hand Landmark Extraction** and **ArSL Gloss Preprocessing**.
        For live end-to-end video sign-to-text classification, visit the deployed Space:
        **[NadaHaimn/arabic-sign-to-text](https://huggingface.co/spaces/NadaHaimn/arabic-sign-to-text)**.
        """
    )

    with gr.Tab("Pose & Hand Landmark Extractor"):
        with gr.Row():
            img_in = gr.Image(type="numpy", label="Upload Sign Frame")
            img_out = gr.Image(type="numpy", label="Detected Pose & Hand Keypoints")
        status_out = gr.Textbox(label="Keypoint Summary", interactive=False)
        run_btn = gr.Button("Extract Keypoints", variant="primary")
        run_btn.click(fn=extract_pose_preview, inputs=[img_in], outputs=[img_out, status_out])

    with gr.Tab("Gloss Sequence Preprocessor (mT5-LoRA Ready)"):
        gloss_in = gr.Textbox(
            label="Arabic Sign Gloss Sequence",
            placeholder="مثال: انا ذهاب جامعة اليوم",
            rtl=True,
            text_align="right",
        )
        gloss_out = gr.Textbox(
            label="Normalized Gloss Sequence",
            interactive=False,
            rtl=True,
            text_align="right",
        )
        norm_btn = gr.Button("Normalize Gloss", variant="primary")
        norm_btn.click(fn=preview_gloss_normalization, inputs=[gloss_in], outputs=[gloss_out])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="cyan", neutral_hue="slate"))
