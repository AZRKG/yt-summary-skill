---
name: yt-summary
description: Transcribes YouTube links locally (NVIDIA GPU, Whisper), then summarizes and consolidates them - by default the calling model writes the summary, optionally a local LLM does. Use when asked to analyze, summarize or organize a YouTube video, e.g. "유튜브 영상 분석/요약/정리해줘", or when a YouTube link comes with a request to organize its content.
---

# YouTube video analysis (local transcription + summary)

Transcription always runs locally. **You (the model running this skill) summarize, review and consolidate**, unless the user asks for a local model to write the summary.

## 1. Get the transcript

```powershell
yt-summary "<url1>" "<url2>"
```

- Always quote URLs (because of `&`).
- Long videos can take more than 10 minutes, so run in the background. For reference, transcribing a 108-minute video took about 6 minutes.
- Output: `~/yt-summary/<video-id>/transcript.txt` (title, channel, length, source, link and chapters, then timestamped lines).
- Options: `--auto` (YouTube auto captions: faster, but names come out wrong and passages go missing), `--whisper` (ignore manual subtitles), `--out <dir>`, `--summary-model` (section 3).
- Script: `~/tools/yt-summary/yt_summary.py`. If a `transcript.txt` from an earlier run exists, use it instead of transcribing again. Reuse an existing `summary.md` only if it matches the requested mode: its `요약 모델` line names the local model (older files without that line came from Qwen3.5-9B).

## 2. Summarize (default)

Read the **entire** `transcript.txt`. Long transcripts do not fit in one read, so keep paging until the end, and summarize chapter by chapter (or section by section) before combining.

Rules:

- Use only what the transcript says. Do not invent facts, figures or names, and do not correct or rebut the video from your own knowledge here.
- Mark names that look like speech recognition errors with `(?)`.

Save `~/yt-summary/<video-id>/summary.md`, in Korean, with a `요약 모델: <your model name>` line and these sections:

```markdown
## 한 줄 요약
## 핵심 내용        (5-8 items, each ending with its [mm:ss])
## 흐름             (each section's start [mm:ss] and content)
## 수치·고유명사    (only those relevant to the video's claims)
## 확인이 필요한 주장  (claims worth verifying; no answers or alternatives)
```

## 3. Local summary (only when asked)

Use this when the user asks for a local model or names one.

```powershell
yt-summary "<url>" --summary-model local            # Qwen3.5-9B
yt-summary "<url>" --summary-model "D:\models\x.gguf"  # another GGUF
```

The script writes `summary.md` (and `combined-*.md` for two or more videos, skipped if the input is too long). Then review it: read `summary.md`, and check `transcript.txt` when the summary is truncated or has collapsed into a timetable-like list (common with long videos), a statement seems reversed, names look odd, or you are summarizing a specific person's views. Tell the user how much you read.

## 4. Speakers and quotes

For compilation or conversation videos, **first check whether there is more than one speaker.** Look at the chapters and the description.

```bash
yt-dlp --js-runtimes node --skip-download --print "%(description)s" "<url>"
```

Do not mix other participants' words into one person's views. If you inferred the speaker, say it is an inference. When a compilation overlaps with a standalone video, cover that content only once. Verify quotes against the transcript.

## 5. Deliverables

- Save the consolidated document in `~/yt-summary/` as Markdown. Write it, and your reply, in Korean.
- If there is a topic the user especially wants, write a separate document for it and include the key points in your reply. If they named no topic, do not ask; just write the consolidated document.
- Link the evidence with timestamps: `https://www.youtube.com/watch?v=<ID>&t=<seconds>s`.
- Keep the video's content separate from your own opinion. Mark figures and claims you have not verified as unverified.
