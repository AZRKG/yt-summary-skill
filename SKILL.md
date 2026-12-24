---
name: yt-summary
description: Transcribes YouTube links locally (NVIDIA GPU, Whisper), then summarizes and consolidates them - by default the calling model writes the summary, optionally the user's own running local model does. Use when asked to analyze, summarize or organize a YouTube video, e.g. "유튜브 영상 분석/요약/정리해줘", or when a YouTube link comes with a request to organize its content.
---

# YouTube video analysis (local transcription + summary)

Transcription always runs locally. **You (the model running this skill) summarize, review and consolidate**, unless the user asks for a local model to write the summary.

## 1. Get the transcript

```powershell
yt-summary "<url1>" "<url2>"
```

- Always quote URLs (because of `&`). Outside PowerShell (Git Bash, cmd) call `yt-summary.cmd` and pass links as `https://youtu.be/<id>`: the `.cmd` can cut the command at `&` even inside quotes.
- If one video fails, the script reports it, finishes the others and exits with code 1. Tell the user which one failed.
- Long videos can take more than 10 minutes, so run in the background. For reference, transcribing a 108-minute video took about 6 minutes.
- Output: `~/yt-summary/<video-id>/transcript.txt` (title, channel, length, source, link and chapters, then timestamped lines).
- Options: `--auto` (YouTube auto captions: faster, but names come out wrong and passages go missing), `--whisper` (ignore manual subtitles), `--whisper-model <name>` (below), `--out <dir>`, `--summary-model`, `--summary-url` (section 3), `--gpu <n>`.
- **Whisper model:** `large-v3-turbo` by default. Only when the user asks for the full model ("large-v3", "not turbo", "터보 말고", or just "Whisper" as opposed to turbo, e.g. "위스퍼로 해줘"), add `--whisper-model large-v3` (about 4x slower, about twice the VRAM). Manual subtitles still come first; add `--whisper` too if the user wants them ignored. An existing transcript made with another Whisper model does not satisfy such a request (see its `스크립트` / `Transcript source` line).
- **GPU:** only when Whisper is needed and the PC has two or more GPUs, the script lists them and stops. Ask the user which one, then rerun with the printed `--gpu` command. With one GPU, do not ask.
- Script: `~/tools/yt-summary/yt_summary.py`. If a `transcript.txt` from an earlier run exists, use it instead of transcribing again. Reuse an existing `summary.md` only if it matches the requested mode and output language: its `요약 모델` / `Summary model` line names the model (older files without that line came from Qwen3.5-9B).
- **Output language:** the `출력 언어` / `Output language` line in `transcript.txt` follows the system language (Korean or English). Write all files in that language unless the user asks for another one; if an old transcript has no such line, use the user's language. Set `YT_SUMMARY_LANG=ko` or `en` before running to override.

## 2. Summarize (default)

Read the **entire** `transcript.txt`. Long transcripts do not fit in one read, so keep paging until the end, and summarize chapter by chapter (or section by section) before combining.

Rules:

- Use only what the transcript says. Do not invent facts, figures or names, and do not correct or rebut the video from your own knowledge here.
- Mark names that look like speech recognition errors with `(?)`.

Save `~/yt-summary/<video-id>/summary.md` in the output language, with a model line (`요약 모델:` or `Summary model:` plus your model name) and these sections:

| Korean | English | Content |
|---|---|---|
| `## 한 줄 요약` | `## One-line summary` | |
| `## 핵심 내용` | `## Key points` | 5-8 items, each ending with its [mm:ss] |
| `## 흐름` | `## Flow` | each section's start [mm:ss] and content |
| `## 수치·고유명사` | `## Figures and names` | only those relevant to the video's claims |
| `## 확인이 필요한 주장` | `## Claims to verify` | claims worth checking; no answers or alternatives |

## 3. Local summary (only when asked)

Use this when the user asks for a local model or names one. The script uses a model server the user **already has running** (Ollama, LM Studio, llama.cpp, Strata, KoboldCpp, Jan, vLLM); it never starts one, and neither do you.

```powershell
yt-summary "<url>" --summary-model local                      # find a running server
yt-summary "<url>" --summary-model "qwen3.5:9b"                # a model ID on it
yt-summary "<url>" --summary-url http://127.0.0.1:8080         # a given address
```

- If the script lists several models and stops, ask the user which one, then rerun with the printed command.
- If it finds no server, tell the user to start theirs or give you the address.
- Use a `--summary-url` outside this PC only if the user asked for it: the transcript is sent there.
- A model already loaded on the same GPU can make Whisper fail or fall back to the CPU, which is much slower.

The script writes `summary.md` (and `combined-*.md` for two or more videos, skipped if the input is too long). Then review it: read `summary.md`, and check `transcript.txt` when the summary is truncated or has collapsed into a timetable-like list (common with long videos), a statement seems reversed, names look odd, or you are summarizing a specific person's views. Tell the user how much you read.

## 4. Screen captures (ask first)

Before running anything, ask once, for all videos in the request:

1. No captures.
2. Capture the key scenes, and you pick them (recommended).
3. Capture the key scenes, and a local model picks them.

Skip the question if the user already said. If nobody can answer, do not capture. If you cannot read images, offer only 1 and 3.

Run it after the summary exists, one video at a time, with the timestamps of the points that are likely shown on screen (at most 27). Speech and slides can be out of step, so add a second time a few seconds later for points that refer to something on screen.

```powershell
yt-summary "<url>" --capture "12:34,1:02:03"                        # you pick
yt-summary "<url>" --capture "12:34,1:02:03" --capture-model local  # a local vision model picks
```

- Frames go to `~/yt-summary/<video-id>/captures/`. The video is downloaded once (up to 720p) and deleted afterwards.
- **You pick:** first look only at the `sheet*.jpg` contact sheets (nine frames each). Then open just the frames that look like charts, slides, documents or demonstrations, at full size. Add the keepers to `summary.md` next to their points and delete the other frames and the sheets.
- **Local model picks:** the script prints only the frames it kept, with a one-line description. Add them to `summary.md` without opening them, and mark the descriptions as written by the local model. `--capture-model` also takes a model ID, and `--summary-url` sets the server.

## 5. Speakers and quotes

For compilation or conversation videos, **first check whether there is more than one speaker.** Look at the chapters and the description.

```bash
yt-dlp --js-runtimes node --skip-download --print "%(description)s" "<url>"
```

Do not mix other participants' words into one person's views. If you inferred the speaker, say it is an inference. When a compilation overlaps with a standalone video, cover that content only once. Verify quotes against the transcript.

## 6. Deliverables

- Save the consolidated document in `~/yt-summary/` as Markdown, in the output language. Reply in the user's language.
- If there is a topic the user especially wants, write a separate document for it and include the key points in your reply. If they named no topic, do not ask; just write the consolidated document.
- Link the evidence with timestamps: `https://www.youtube.com/watch?v=<ID>&t=<seconds>s`.
- Keep the video's content separate from your own opinion. Mark figures and claims you have not verified as unverified.
