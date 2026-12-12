import cv2
import numpy as np
from faster_whisper import WhisperModel

def transcribe_offline_audio(audio_bytes: bytes, model_size: str = "base.en") -> str:
    # Runs 100% locally on CPU/GPU; audio stays in memory only
    model = WhisperModel(model_size, device="auto", compute_type="int8", local_files_only=True)
    import io
    segments, _ = model.transcribe(io.BytesIO(audio_bytes), beam_size=1)
    return " ".join(seg.text.strip() for seg in segments)

def analyze_frame_metrics_ephemeral(image_bytes: bytes) -> dict:
    # Extracts non-identifying luminance/motion stats in RAM; discards raw frame immediately
    arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    mean_luminance = float(np.mean(frame))
    edge_density = float(np.mean(cv2.Canny(frame, 100, 200) > 0))
    del frame, arr  # Explicit memory cleanup—no biometric storage
    return {"mean_luminance": round(mean_luminance, 3), "edge_density": round(edge_density, 4)}
