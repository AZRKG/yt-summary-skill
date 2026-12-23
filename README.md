# yt-summary

유튜브 링크를 로컬에서 전사·요약(Whisper large-v3 + Qwen3.5-9B)한 뒤 클라우드 모델이 검토하는 에이전트 스킬입니다.
Windows + NVIDIA GPU(8GB) 기준입니다.

## 파일 배치

| 저장소 파일 | 둘 곳 (`%USERPROFILE%` 기준) |
|---|---|
| `SKILL.md` | `.agents\skills\yt-summary\` (Claude Code는 `.claude\skills\yt-summary\`) |
| `scripts\yt_summary.py` | `tools\yt-summary\` |
| `scripts\transcribe.py` | `tools\whisper\` |
| `scripts\yt-summary.cmd` | `.local\bin\` (PATH에 있어야 함) |

## 필요한 것

- `tools\whisper`에 Python 가상환경: `faster-whisper`, `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`
- `.local\bin\yt-dlp.exe` (`yt-dlp[default]`), Node.js
- llama.cpp: `AppData\Local\llama.cpp\llama-server.exe`
- 모델: `.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf`

## 주의

- 두 스크립트 모두 **두 번째 GPU(인덱스 1)** 를 씁니다. GPU가 하나면 `CUDA_VISIBLE_DEVICES`의 `"1"`을 `"0"`으로 바꾸세요(`yt_summary.py`, `transcribe.py`).
- 새 PC에 처음부터 설치하는 과정은 시험하지 않았습니다.
