import numpy as np
import pandas as pd
import librosa
import os

import tensorflow as tf
import tensorflow_hub as hub

# Reload the model
current_direction = os.path.dirname(os.path.abspath(__file__))
deepfake_model = tf.saved_model.load(
    os.path.join(current_direction, "artifact/ann_human_or_bot")
)


def load_wav_16k_mono(filename):
    try:
        """Load a WAV file and resample to 16 kHz mono."""
        sound_sample, sr = librosa.load(filename, sr=16000)
        return sound_sample

    except Exception as e:
        print("load_wav_16k_mono")
        return None


def infa_deepfake(audio_path):
    try:
        testing_wav_data = load_wav_16k_mono(audio_path)
        if testing_wav_data is None:
            return 0, "ERROR", 0.0

        # Access model signature
        infer = deepfake_model.signatures["serving_default"]

        # Convert input to tensor
        input_tensor = tf.convert_to_tensor(testing_wav_data, dtype=tf.float32)

        # Run inference
        output = infer(input_tensor)
        predictions = output["output_0"]  # model output

        # Convert tensor to numpy
        predictions_np = predictions.numpy().squeeze()

        # Handle case where output is scalar or malformed
        if predictions_np.ndim == 0:
            return 0, "ERROR", 0.0

        # Class names
        my_classes = ["FAKE", "REAL"]

        # Predicted class index
        pred_idx = int(np.argmax(predictions_np))
        human_bot = my_classes[pred_idx]

        # Confidence = probability/score of predicted class
        confidence = float(predictions_np[pred_idx])

        # Optional: normalize if outputs do not sum to 1
        total = float(np.sum(predictions_np))
        if total > 0:
            confidence = confidence / total

        status = 1
        return status, human_bot, confidence

    except Exception as e:
        print("infa")
        return 0, str(e), 0.0