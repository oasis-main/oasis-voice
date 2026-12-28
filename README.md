# oasis-voice

oasis-voice is a self-hosted speech server. It gives speech-to-text (STT) and
text-to-speech (TTS) to agents over HTTP and WebSocket. The openclaw voice
plugin of oasis-claw uses it as a sidecar container.

The server uses only models and code with permissive licenses (MIT,
Apache-2.0, CC-BY-4.0).

## Status

The `lite` tier works for STT and TTS:

- STT: Moonshine (ONNX runtime), CPU only.
- TTS: Piper, CPU only.

The other tiers are declared in `src/oasis_voice/tiers.py`, but they have no
backend adapter yet. If you select one of them, the server stops at startup
with `NotImplementedError` from `src/oasis_voice/loader.py`.

The `revision` and `sha256` fields of the tiers are not pinned yet (`"TBD"`).
The Piper voice files have pinned SHA-256 values in
`src/oasis_voice/scripts/download_weights.py`.

## Features

- One tier resolver at startup (`src/oasis_voice/config.py`). The STT tier and
  the TTS tier are independent.
- The server stops at startup if a tier needs a GPU and no GPU is present, or
  if the GPU has too little memory.
- STT reads WAV, FLAC and Vorbis in OGG directly. STT reads other formats
  (for example Opus, MP3, M4A) through `ffmpeg`.
- TTS returns WAV, or Opus in an OGG container (`?format=opus`) for
  voice-note channels.
- Streaming STT and streaming TTS over WebSocket.
- Voice list endpoint that does not load the model.
- Optional lazy model load on the first request (`VOICE_SKIP_WARMUP=1`).
- Weight download script with SHA-256 checks.

### Tier registry

| Tier | STT model | License | TTS model | License | Adapter |
|---|---|---|---|---|---|
| `lite` | Moonshine Base | MIT | Piper | MIT | yes |
| `default` | Distil-Whisper small.en | MIT | Kokoro-82M | Apache-2.0 | no |
| `stream-light` | Sherpa-ONNX Streaming Zipformer | Apache-2.0 | — | — | no |
| `natural` | — | — | MeloTTS | MIT | no |
| `style` | — | — | StyleTTS 2 (gruut variant) | MIT | no |
| `clone-light` | — | — | OpenVoice v2 | MIT | no |
| `stream-pro` | Voxtral-Mini-4B-Realtime (GPU) | Apache-2.0 | — | — | no |
| `accuracy` | NVIDIA Parakeet TDT 0.6B v2 (GPU) | CC-BY-4.0 | — | — | no |
| `clone-pro` | — | — | CosyVoice 2 (GPU) | Apache-2.0 | no |

Do not add a model with a non-commercial or research-only license. The
`LicenseT` type in `tiers.py` allows only MIT, Apache-2.0 and CC-BY-4.0.

## HTTP and WebSocket API

The server listens on port 8731.

| Method | Path | Function |
|---|---|---|
| GET | `/healthz` | Liveness, active tiers, load state, GPU presence. |
| GET | `/v1/tiers` | All declared tiers and the active STT and TTS tier. |
| POST | `/v1/stt/transcribe` | Multipart field `audio`. Returns text, timing, confidence, language. |
| WS | `/v1/stt/stream?sample_rate=16000` | Send binary PCM frames. Receive JSON partial and final transcripts. |
| POST | `/v1/tts/speak?format=wav\|opus` | JSON body `{"text": "...", "voice": "piper:<voice>[#<speaker>]"}`. Returns audio. |
| WS | `/v1/tts/stream` | Send one JSON message `{"text": "...", "voice": "..."}`. Receive a JSON header, binary `pcm_s16le` frames, and JSON boundaries. |
| POST | `/v1/voice/clone` | Multipart fields `audio` (WAV) and `voice_id`. Returns 501 when the active TTS backend cannot clone (the `lite` tier cannot). |
| GET | `/v1/voices` | Installed preset voices and cloned voices of the active TTS backend. |

## Install

Requirements: Python 3.11 or later. `ffmpeg` on `PATH` for non-WAV input and
for Opus output.

1. Create a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the package with the `lite` tier extras and the test tools:

   ```bash
   pip install -e ".[lite-stt,lite-tts,test]"
   ```

The extras in `pyproject.toml` follow the tiers: `lite-stt`, `default-stt`,
`stream-light`, `stream-pro`, `accuracy`, `lite-tts`, `default-tts`,
`natural`, `style`, `clone-light`, `clone-pro`. The bundle `cpu` installs the
CPU tiers. The bundle `gpu` installs the GPU tiers.

3. Download a Piper voice:

   ```bash
   oasis-voice-download lite-tts
   oasis-voice-download piper:en_US-lessac-high
   ```

The `useful-moonshine-onnx` package downloads the Moonshine model from
Hugging Face on the first load. To fetch the model before the first request,
run `oasis-voice-download lite-stt`.

## Configuration

All configuration is in environment variables.

| Variable | Default | Function |
|---|---|---|
| `VOICE_STT_TIER` | `lite` | STT tier name from `tiers.py`. |
| `VOICE_TTS_TIER` | `lite` | TTS tier name from `tiers.py`. |
| `VOICE_SKIP_WARMUP` | unset | Set to `1` to load the models on the first request, not at startup. |
| `VOICE_MOONSHINE_MODEL` | `moonshine/base` | Moonshine model name. |
| `VOICE_STT_MAX_CHUNK_MS` | `4000` | Maximum length of one streaming STT chunk, in milliseconds. |
| `VOICE_STT_SILENCE_MS` | `600` | Silence length that ends a streaming STT chunk, in milliseconds. |
| `VOICE_STT_SILENCE_RMS` | `0.005` | RMS level below which the audio is silence. |
| `VOICE_PIPER_DEFAULT_VOICE` | `en_US-lessac-high` | Piper voice when the request gives no voice. |
| `VOICE_PIPER_VOICE_DIR` | unset | First folder to search for Piper voice files. |
| `VOICE_WEIGHTS_DIR` | unset | Download folder for `oasis-voice-download`. |
| `XDG_DATA_HOME` | unset | If set, voices and weights go in `$XDG_DATA_HOME/oasis-voice`. |

Without `VOICE_WEIGHTS_DIR` and `XDG_DATA_HOME`, the data folder is
`~/.local/share/oasis-voice`.

## Run

Run the server locally:

```bash
uvicorn oasis_voice.main:app --host 127.0.0.1 --port 8731
```

Run the CPU container:

```bash
docker compose -f docker/docker-compose.yml --profile cpu up --build
```

The GPU profile (`--profile gpu`, `docker/Dockerfile.gpu`) selects the
`stream-pro` and `clone-pro` tiers. These tiers have no adapter yet, so the
GPU container does not start successfully.

The CPU image does not contain model weights. Mount a volume on
`/srv/weights`, or download the weights after the container starts.

## Test

```bash
source .venv/bin/activate
python -m pytest -q
```

The tests do not need the model packages or network access. Tests that need
`ffmpeg` are skipped when `ffmpeg` is not on `PATH`.

## Repository layout

```
oasis-voice/
├── README.md
├── pyproject.toml                  dependencies, tier extras, test extra
├── docker/
│   ├── Dockerfile.cpu              CPU image (extras: cpu)
│   ├── Dockerfile.gpu              GPU image (extras: cpu, gpu); no adapter yet
│   └── docker-compose.yml          profiles: cpu, gpu
├── src/oasis_voice/
│   ├── main.py                     FastAPI application and routes
│   ├── config.py                   environment to active tiers, GPU check
│   ├── tiers.py                    tier registry
│   ├── loader.py                   tier backend name to adapter class
│   ├── audio.py                    WAV, Opus, ffmpeg decode, framing, sentence split
│   ├── stt/
│   │   ├── base.py                 STTBackend interface
│   │   └── moonshine.py            lite STT adapter
│   ├── tts/
│   │   ├── base.py                 TTSBackend interface
│   │   └── piper.py                lite TTS adapter
│   └── scripts/
│       └── download_weights.py     oasis-voice-download command
└── tests/
```

## Open design items

1. Weight pinning. Each tier must get a real `revision` and `sha256` before
   it is used in production. The download script deletes a file with a wrong
   hash and exits with a non-zero status.
2. GPU tiers. `stream-pro` needs vLLM. `clone-pro` needs `vllm-omni`. The two
   packages cannot share one Python process easily. A possible design runs
   each one in its own subprocess behind a local HTTP proxy.
3. Voice cloning consent. `/v1/voice/clone` must require a consent
   attestation before a cloning tier goes live. The API shape must allow it.
