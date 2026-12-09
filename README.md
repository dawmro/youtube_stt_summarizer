# YouTube STT Summarizer

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/downloads/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama-orange)](https://ollama.ai)
[![LangChain](https://img.shields.io/badge/RAG-LangChain-green)](https://python.langchain.com/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-red)](https://gradio.app/)
[![yt-dlp](https://img.shields.io/badge/Audio%20Download-yt--dlp-blue)](https://github.com/yt-dlp/yt-dlp)
[![Deno](https://img.shields.io/badge/Runtime-Deno-blue)](https://deno.com/)




A local tool that summarizes YouTube videos and answers questions about their content.

The tool uses speech-to-text, Ollama, and Retrieval-Augmented Generation (RAG). All processing runs on your computer. No cloud APIs are required.

## Table of contents

- [Features](#features)
- [How it works](#how-it-works)
- [Cache](#cache)
- [Quick start](#quick-start)
- [Use the application](#use-the-application)
- [Configuration](#configuration)
- [Improve performance](#improve-performance)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)
- [Security and privacy](#security-and-privacy)
- [Resources](#resources)

## Features

- Summarize YouTube videos with a local language model.
- Ask questions about a video transcript.
- Get answers with clickable timestamps.
- Reuse cached audio, transcripts, summaries, and retrieval indexes.
- Process long videos with hierarchical summarization.
- Run all audio and text processing locally.
- Isolate sessions for multiple users.
- Use a Gradio interface with progress indicators.

![Summarize tab](https://github.com/dawmro/youtube_stt_summarizer/blob/main/img/view_summarize.png?raw=true)

![Q&A tab](https://github.com/dawmro/youtube_stt_summarizer/blob/main/img/view_qa.png?raw=true)

![Cross-Video Q&A tab](https://github.com/dawmro/youtube_stt_summarizer/blob/main/img/view_crossvideo_qa.png?raw=true)

## How it works

```
YouTube video
    │
    ▼
Audio acquisition & preprocessing
    yt-dlp → FFmpeg → 16 kHz mono WAV
    │
    ▼
Speech-to-text
    faster-whisper
    │
    ▼
Transcript + segments + timestamps
    │
    ├──► Persistent transcript cache (SQLite)
    ├──► File cache (audio, downloads, retrieval chunks)
    │
    ├──► Summarization (Ollama)
    ├──► Retrieval indexing (embeddings → semantic chunks → Qdrant + BM25)
    ├──► Speaker diarization (pyannote or pause detection + LLM)
    └──► Auto-chapters (LLM-based topic segmentation)
                 │
                 ▼
        Timestamp-aware RAG
        Qdrant dense search + BM25 keyword search + weighted fusion
                 │
                 ▼
        Gradio user interface
        Summaries, conversational Q&A, clickable citations,
        exports, and multi-video search
```

The application processes a video in five stages:

1. Download the audio with `yt-dlp`.
2. Convert the audio to 16 kHz mono WAV with `ffmpeg`.
3. Transcribe the audio with `faster-whisper`.
4. Summarize the transcript or create a FAISS retrieval index.
5. Answer questions with retrieved transcript segments.

The application caches each stage separately. A change to the LLM model removes only the summary cache. It does not remove the transcript or retrieval-index cache.

### Main components

| Component | Technology | Purpose |
|---|---|---|
| User interface | Gradio | Shows the Summarize and Q&A tabs |
| Audio download | yt-dlp | Downloads YouTube audio |
| Audio conversion | ffmpeg | Creates a 16 kHz mono WAV file |
| Speech-to-text | faster-whisper | Creates a transcript with timestamps |
| Language model | Ollama | Summarizes text and answers questions |
| Embeddings | Ollama | Creates vectors for retrieval |
| Vector store | FAISS | Finds relevant transcript segments |
| Text processing | LangChain | Manages prompts, chunks, and chains |

### Retrieval settings

The Q&A feature retrieves the top 4 transcript chunks.

Each retrieval chunk is a 1,000-character sliding window. Adjacent chunks overlap by one transcript segment.

The application sends the retrieved chunks to the LLM with source labels `S1` to `S4`. It adds timestamp links to the answer.

## Cache

The application stores cached files in the `cache/` directory.

```text
cache/
├── audio_cache/
│   └── {video_id}/audio.wav
├── ytdlp_cache/
│   └── {video_id}/source.webm
├── transcript_cache/
│   └── {video_id}{stt_config_hash}.json
├── summary_cache/
│   └── {video_id}{mode}{summary_config_hash}{transcript_hash}.json
└── retrieval_cache/
    └── {video_id}{retrieval_config_hash}{transcript_hash}/
        ├── chunks.json
        └── index.faiss
```

The cache filename includes a settings hash. If you change a relevant setting, the application creates a new cache file.

| Change | Transcript | Summary | FAISS index |
|---|---|---|---|
| New video URL | Rebuild | Rebuild | Rebuild |
| Change Whisper settings | Rebuild | Rebuild | Rebuild |
| Change LLM model or prompt | Reuse | Rebuild | Reuse |
| Change embedding model | Reuse | Reuse | Rebuild |
| Same video and settings | Reuse | Reuse | Reuse |

## Quick start

### Requirements

- Python 3.12
- Ollama
- ffmpeg
- Approximately 15 GB of free disk space
- A CUDA GPU is optional

### Install the application

1. Clone the repository:

   ```sh
   git clone https://github.com/dawmro/youtube_stt_summarizer.git
   ```

2. Go to the project directory:

   ```sh
   cd youtube_stt_summarizer
   ```

3. Create a virtual environment:

   ```sh
   py -3.12 -m venv env
   ```

4. Activate the virtual environment:

   Windows:

   ```sh
   env\Scripts\activate
   ```

   macOS or Linux:

   ```sh
   source env/bin/activate
   ```

5. Install the Python packages:

   ```sh
   pip install -r requirements.txt
   ```

6. Download the required Ollama models:

   ```sh
   ollama pull llama3.1:8b-instruct-q8_0
   ollama pull mxbai-embed-large
   ```

7. Start Ollama:

   ```sh
   ollama serve
   ```

8. Start the application:

   ```sh
   python app.py
   ```

9. Open this URL in a browser:

   ```text
   http://localhost:7860/
   ```

## Use the application

### Summarize a video

1. Open the **Summarize** tab.
2. Enter a YouTube URL.
3. Select **Summarize**.
4. Wait for the audio download, transcription, and summarization to finish.
5. Read the summary.

The application shows progress during audio download and transcription. On a repeat run, it uses the cached transcript and summary.

### Ask a question

1. Open the **Q&A** tab.
2. Enter a question.
3. Select **Ask**.
4. Read the answer.
5. Select a timestamp to open the video at that time.

The application finds the four most relevant transcript segments. It sends these segments to the LLM and adds timestamp links to the answer.

### Supported URLs

```text
https://www.youtube.com/watch?v=VIDEO_ID
https://youtu.be/VIDEO_ID
https://www.youtube.com/shorts/VIDEO_ID
```

The application does not support private videos, members-only videos, or live streams.

## Configuration

Edit the `AppConfig` dataclass at the top of `app.py`.

### Models

```python
llm_model: str = "llama3.1:8b-instruct-q8_0"
embedding_model: str = "mxbai-embed-large"
```

Recommended models:

```sh
# Balanced speed and quality
ollama pull llama3.1:8b-instruct-q8_0

# Lower memory use
ollama pull llama3.1:8b-instruct-q4_0

# Lightweight embedding model
ollama pull nomic-embed-text
```

### Whisper settings

```python
whisper_model_size: str = "small"
whisper_device: str = "cpu"
whisper_compute_type: str = "int8"
whisper_language: Optional[str] = None
whisper_beam_size: int = 1
whisper_vad_filter: bool = False
```

| Setting | Options | Effect |
|---|---|---|
| `whisper_model_size` | `tiny`, `base`, `small`, `medium`, `large-v3` | Larger models are more accurate and slower |
| `whisper_device` | `cpu`, `cuda` | Use `cuda` for GPU transcription |
| `whisper_compute_type` | `int8`, `float16` | Use `int8` on CPU. Use `float16` on GPU |
| `whisper_language` | `None`, `"en"`, `"pl"` | Set a language to skip detection |
| `whisper_beam_size` | `1` to `5` | Higher values improve accuracy and reduce speed |
| `whisper_vad_filter` | `True`, `False` | Remove silence before transcription |

### Whisper model trade-offs

| Model | Approximate memory use | Relative speed | Accuracy |
|---|---:|---:|---|
| `tiny` | ~1 GB | ~10x | Lower |
| `base` | ~1 GB | ~7x | Medium |
| `small` | ~2 GB | ~4x | Good |
| `medium` | ~5 GB | ~2x | Better |
| `large-v3` | ~10 GB | 1x | Best |

Use `small` for a balance of speed and accuracy. Use `medium` or `large-v3` when accuracy is more important than speed.

## Improve performance

### Use a GPU

Set these values in `AppConfig`:

```python
whisper_device: str = "cuda"
whisper_compute_type: str = "float16"
```

Use `int8_float16` if GPU memory is limited.

### Use batched transcription

For CPU systems, use `BatchedInferencePipeline`. It processes audio chunks in parallel and can reduce transcription time by approximately 2 to 3 times.

```python
from faster_whisper import WhisperModel, BatchedInferencePipeline

model = WhisperModel(
    CFG.whisper_model_size,
    device="cpu",
    compute_type="int8"
)

whisper = BatchedInferencePipeline(model=model)

segments, info = whisper.transcribe(
    str(audio_path),
    batch_size=8
)
```

### Improve transcription accuracy

Use these settings when accuracy is more important than speed:

```python
whisper_vad_filter: bool = True
whisper_beam_size: int = 5
whisper_language: str = "en"
```

- Set `whisper_vad_filter` to `True` to remove silence.
- Set `whisper_beam_size` to `5` to improve accuracy.
- Set `whisper_language` to the video language to skip language detection.

### Warm up Whisper

CTranslate2 loads model weights during the first transcription. Later transcriptions are faster.

To load the model at startup, add this warmup function:

```python
import numpy as np

def warmup_whisper(whisper: WhisperModel) -> None:
    audio = np.zeros(16000, dtype=np.float32)
    segments, _ = whisper.transcribe(audio, language="en")
    list(segments)
```

Call `warmup_whisper(whisper)` after you create the Whisper model.

## Tests

Run the tests with this command:

```sh
pytest -v
```

The tests use stubs for Whisper and Ollama. You do not need to download models to run them.

## Troubleshooting

### Ollama is not available

1. Check that Ollama is running:

   ```sh
   curl http://localhost:11434/api/tags
   ```

2. If the command fails, start Ollama:

   ```sh
   ollama serve
   ```

### A required model is missing

Run this command:

```sh
ollama pull llama3.1:8b-instruct-q8_0
ollama pull mxbai-embed-large
```

### Memory use is too high

1. Download the smaller model:

   ```sh
   ollama pull llama3.1:8b-instruct-q4_0
   ```

2. Set this value in `AppConfig`:

   ```python
   llm_model: str = "llama3.1:8b-instruct-q4_0"
   ```

### First transcription is slow

CTranslate2 loads model weights on first use. Use the warmup function in [Warm up Whisper](#warm-up-whisper).

### ffmpeg is not found

1. Install ffmpeg.
2. Add ffmpeg to your system `PATH`.
3. Verify the installation:

   ```sh
   ffmpeg -version
   ```

### yt-dlp download fails

Update yt-dlp:

```sh
pip install -U yt-dlp
```

### Remove old cache files

```sh
# Windows
rmdir /s /q cache

# macOS or Linux
rm -rf cache/
```

## FAQ

**Can I use a cloud model?**  
Yes. Replace the Ollama objects in `build_runtime()` with a LangChain-compatible provider.

**Does the application support private videos?**  
No. The video must be publicly available.

**Can I export a summary?**  
Not directly. The application stores summaries as JSON files in `cache/summary_cache/`.

**Is there a maximum video length?**  
No. The application divides long transcripts into chunks and summarizes them in up to four passes.

**Why is the first transcription slow?**  
CTranslate2 loads model weights on first use. Use the warmup function to load them at startup.

**Can users run videos at the same time?**  
The Gradio queue processes one request at a time. Session state keeps each user’s transcript and index separate.

## Security and privacy

- The application processes audio and transcripts locally.
- The application does not require cloud API keys.
- Ollama listens on `localhost:11434` by default.
- Prevent external access to Ollama on a shared computer.

## Resources

- [Ollama documentation](https://github.com/ollama/ollama)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [LangChain documentation](https://python.langchain.com/)
- [Gradio documentation](https://www.gradio.app/docs/)
- [FAISS documentation](https://github.com/facebookresearch/faiss)
- [yt-dlp](https://github.com/yt-dlp/yt-dlp)
