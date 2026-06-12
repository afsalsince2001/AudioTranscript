import os
import argparse
import json
from datetime import timedelta

def fmt_time(s: float) -> str:
    td = timedelta(seconds=float(s))
    total_seconds = td.total_seconds()
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = total_seconds % 60
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
    return f"{minutes:02d}:{seconds:06.3f}"


def diarize_with_pyannote(audio_path, hf_token):
    try:
        from pyannote.audio import Model
        from pyannote.core import Segment
    except Exception as e:
        raise RuntimeError("pyannote.audio not available: " + str(e))

    model = Model.from_pretrained("pyannote/speaker-diarization-3.0", use_auth_token=hf_token)
    diarization = model(audio_path)
    return diarization


def assign_speakers_to_segments(diarization, segments):
    assigned = []
    for seg in segments:
        start = seg["start"]
        end = seg["end"]
        overlaps = {}
        for turn, _, label in diarization.itertracks(yield_label=True):
            ov_start = max(start, turn.start)
            ov_end = min(end, turn.end)
            if ov_end > ov_start:
                overlaps[label] = overlaps.get(label, 0.0) + (ov_end - ov_start)
        speaker = max(overlaps, key=overlaps.get) if overlaps else "SPEAKER_UNKNOWN"
        seg_copy = seg.copy()
        seg_copy["speaker"] = speaker
        assigned.append(seg_copy)
    return assigned


def main():
    parser = argparse.ArgumentParser(description="Transcribe and optionally diarize an audio file.")
    parser.add_argument("audio", help="Path to audio file (wav/mp3/etc.)")
    parser.add_argument("--model", default="medium", help="Whisper model size (tiny, base, small, medium, large)")
    parser.add_argument("--device", default="cpu", help="Device: cpu or cuda")
    parser.add_argument("--diarize", action="store_true", help="Run speaker diarization (requires Hugging Face token) ")
    args = parser.parse_args()

    audio_path = args.audio
    model_name = args.model
    device = args.device

    try:
        import whisper
    except Exception as e:
        print("Missing dependency whisper; install requirements and try again.")
        raise

    print(f"Loading Whisper model '{model_name}' on {device}...")
    model = whisper.load_model(model_name, device=device)
    print("Transcribing...")
    result = model.transcribe(audio_path)

    # Extract segments with timestamps
    segments = []
    for seg in result.get("segments", []):
        segments.append({
            "start": float(seg["start"]),
            "end": float(seg["end"]),
            "text": seg.get("text", "").strip(),
            "id": seg.get("id", 0)
        })

    diarization = None
    if args.diarize:
        hf_token = os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if not hf_token:
            print("Diarization requested but no Hugging Face token found in env (HUGGINGFACE_HUB_TOKEN / HF_TOKEN / HUGGINGFACE_TOKEN). Skipping diarization.")
        else:
            print("Running diarization (pyannote)...")
            diarization = diarize_with_pyannote(audio_path, hf_token)
            print("Assigning speaker labels to segments...")
            segments = assign_speakers_to_segments(diarization, segments)
    else:
        # mark unknown speaker
        for seg in segments:
            seg["speaker"] = "SPEAKER_UNKNOWN"

    out_json = os.path.splitext(os.path.basename(audio_path))[0] + ".transcript.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({"segments": segments, "language": result.get("language")}, fh, ensure_ascii=False, indent=2)

    # Print a simple readable transcript with speakers and timestamps
    for seg in segments:
        print(f"[{fmt_time(seg['start'])} - {fmt_time(seg['end'])}] {seg['speaker']}: {seg['text']}")

    print(f"Saved JSON output to {out_json}")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()