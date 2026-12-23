# yt-summary

An agent skill that transcribes and summarizes YouTube videos locally (Whisper large-v3 + Qwen3.5-9B), then has a cloud model review the result.
Built for Windows with a single NVIDIA GPU with 8 GB of VRAM.

Summaries are written in **Korean**: the prompts and console messages in `yt_summary.py` are Korean.

## File layout

| Repository file | Destination (under `%USERPROFILE%`) |
|---|---|
| `SKILL.md` | `.agents\skills\yt-summary\` (for Claude Code: `.claude\skills\yt-summary\`) |
| `scripts\yt_summary.py` | `tools\yt-summary\` |
| `scripts\transcribe.py` | `tools\whisper\` |
| `scripts\yt-summary.cmd` | `.local\bin\` (must be on PATH) |

## Requirements

- A Python virtual environment in `tools\whisper` with `faster-whisper`, `nvidia-cublas-cu12` and `nvidia-cudnn-cu12`
- `.local\bin\yt-dlp.exe` (`yt-dlp[default]`) and Node.js
- llama.cpp (CUDA build): `AppData\Local\llama.cpp\llama-server.exe`
- Model: `.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf`

## GPU

- Both scripts use GPU 0 by default, so a single-GPU machine needs no configuration.
- Transcription and summarization run one after the other. On an 8 GB RTX 5060 the peak was about 5.4 GB (measured with a 19-second clip).
- If the same GPU also drives your display, close other GPU-heavy applications first.
- With more than one GPU, set `CUDA_VISIBLE_DEVICES` to choose one. Indexes follow PCI bus order, as shown by `nvidia-smi`:

  ```powershell
  $env:CUDA_VISIBLE_DEVICES = "1"
  yt-summary "<url>"
  ```

  To make it permanent, add this line to `yt-summary.cmd` before the Python call:

  ```bat
  if not defined CUDA_VISIBLE_DEVICES set "CUDA_VISIBLE_DEVICES=1"
  ```

## Limitations

- A fresh install on a new PC has not been tested.
- Long videos (around 100 minutes) can produce broken or truncated summaries.
- There is no speaker separation.
