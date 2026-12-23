# yt-summary

An agent skill that transcribes YouTube videos locally (Whisper large-v3). By default the model that invokes the skill writes the summary; a local LLM is optional.
Built for Windows with a single NVIDIA GPU with 8 GB of VRAM.

Summaries are written in **Korean**: the skill asks for Korean, and the prompts and console messages in `yt_summary.py` are Korean.

## Summary model

| `--summary-model` | Who summarizes |
|---|---|
| `caller` (default) | The script stops after `transcript.txt`; the model that ran the skill writes the summary. If you run `yt-summary` by hand, you get only the transcript. |
| `local` | Qwen3.5-9B on your GPU |
| path to a `.gguf` | That model on your GPU |

With `caller`, the whole transcript goes to the calling model, so token use grows with video length.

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
- For local summaries only: llama.cpp (CUDA build): `AppData\Local\llama.cpp\llama-server.exe`
- For local summaries only: `.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf`

## GPU

- Both scripts use GPU 0 by default, so a single-GPU machine needs no configuration.
- With a local summary, transcription and summarization run one after the other. On an 8 GB RTX 5060 the peak was about 5.4 GB (measured with a 19-second clip).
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
- With a local model, long videos (around 100 minutes) can produce broken or truncated summaries.
- A model too large for your VRAM is partly run on the CPU by llama.cpp, or fails to load.
- There is no speaker separation.
