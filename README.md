# Transcription + Speaker Diarization

This small utility transcribes audio using `whisperx` and optionally performs speaker diarization using `pyannote.audio`.

Requirements
- Python 3.8+
- FFmpeg installed and on PATH
- A Hugging Face token for diarization (if you want speaker labels)

Install

```bash
pip install -r requirements.txt
```

Usage

Basic transcription:

```bash
python transcribe_diarize.py path/to/audio.wav --model medium
```

With diarization (set HF token in env first):

```bash
set HUGGINGFACE_HUB_TOKEN=your_token_here   # Windows Powershell: $env:HUGGINGFACE_HUB_TOKEN
python transcribe_diarize.py path/to/audio.wav --model medium --diarize
```

Output
- A JSON file `audio_filename.transcript.json` with segments, timestamps, text, and speaker labels (if diarized).
- A plain console transcript showing timestamps and speaker labels.

Notes
- Diarization uses `pyannote/speaker-diarization` from Hugging Face and requires a valid token.
- Large models and diarization can be slow and benefit from a GPU.
