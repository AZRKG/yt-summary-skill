# yt-summary

An agent skill that transcribes YouTube videos locally (Whisper large-v3). By default the model that invokes the skill writes the summary; your own running local model is optional.
Built for Windows with a single NVIDIA GPU with 8 GB of VRAM.

Output follows your system display language: **Korean** on a Korean system, **English** otherwise. This covers console messages, file labels and summaries. Set `YT_SUMMARY_LANG` to `ko` or `en` to override.

## Summary model

| Option | Who summarizes |
|---|---|
| `--summary-model caller` (default) | The script stops after `transcript.txt`; the model that ran the skill writes the summary. If you run `yt-summary` by hand, you get only the transcript. |
| `--summary-model local` | A model server you already have running |
| `--summary-model <model ID>` | That model on the running server |
| `--summary-url <address>` | The server at that address (implies `local`; `YT_SUMMARY_URL` sets a default address) |

The script never starts a model server. It checks the default ports on `127.0.0.1`: 11434 (Ollama), 1234 (LM Studio), 8080 and 9931 (llama.cpp), 5001 (KoboldCpp), 1337 (Jan), 8000 (vLLM). Other OpenAI-compatible servers work through `--summary-url`. If several models are available, it asks which one to use, or prints the commands to choose from. Cloud models listed by Ollama are left out. Servers that require an API key are not supported.

The context length is read from the server where possible (8192 is assumed otherwise), and long transcripts are split to fit.

With `caller`, the whole transcript goes to the calling model, so token use grows with video length.

## File layout

| Repository file | Destination (under `%USERPROFILE%`) |
|---|---|
| `SKILL.md` | `.agents\skills\yt-summary\` (for Claude Code: `.claude\skills\yt-summary\`) |
| `scripts\yt_summary.py` | `tools\yt-summary\` |
| `scripts\transcribe.py` | `tools\whisper\` |
| `scripts\yt-summary.cmd`, `scripts\yt-summary.ps1` | `.local\bin\` (must be on PATH) |

PowerShell runs the `.ps1`, which keeps links with `&` whole (the `.cmd` would cut them there). From Git Bash, pass links as `https://youtu.be/<id>`. If your PowerShell execution policy blocks scripts, allow local ones with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Requirements

- A Python virtual environment in `tools\whisper` with `faster-whisper`, `nvidia-cublas-cu12` and `nvidia-cudnn-cu12`
- `.local\bin\yt-dlp.exe` (`yt-dlp[default]`) and Node.js
- For local summaries only: a running model server with a text model

## GPU

- With one GPU there is nothing to configure and nothing is asked.
- With two or more, the script asks which GPU to run Whisper on (only when Whisper is needed). Run without a terminal, it lists them with the commands to rerun. Pass `--gpu N` (numbered as in `nvidia-smi`) or set `CUDA_VISIBLE_DEVICES` to skip the question.
- A model server that already holds a model on the same GPU takes VRAM away from Whisper, which can then fail or fall back to the much slower CPU. Unload the model or use a smaller one if that happens.

## Tests

`python -m unittest discover tests` (no model server or GPU needed)

## Limitations

- A fresh install on a new PC has not been tested.
- With a local model, long videos (around 100 minutes) can skip parts of the video and give wrong timestamps.
- Of the supported servers, only llama.cpp's `llama-server` and LM Studio have been tried for real (LM Studio with one short video); the others are untested.
- The GPU question has only been tested with a faked list of two GPUs.
- There is no speaker separation.
