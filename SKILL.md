---
name: yt-summary
description: Transcribes and summarizes YouTube links locally (NVIDIA GPU, Whisper + Qwen3.5-9B), then a cloud model reviews and consolidates the result. Use when asked to analyze, summarize or organize a YouTube video, e.g. "유튜브 영상 분석/요약/정리해줘", or when a YouTube link comes with a request to organize its content.
---

# YouTube video analysis (local transcription and summary + cloud review)

Principle: whatever can be done locally is done locally. The cloud model is used for the final review and consolidation.

## 1. Local processing

```powershell
yt-summary "<url1>" "<url2>"
```

- Always quote URLs (because of `&`).
- Long videos can take more than 10 minutes, so run in the background. For reference, transcribing a 108-minute video took about 6 minutes.
- Output: `~/yt-summary/<video-id>/summary.md` and `transcript.txt`. With two or more videos, also `combined-*.md` (skipped if the input is too long).
- Options: `--auto` (YouTube auto captions: faster, but names come out wrong and passages go missing), `--whisper` (ignore manual subtitles), `--out <dir>`.
- Script: `~/tools/yt-summary/yt_summary.py`. If results from an earlier run exist, use them instead of running again.

## 2. Cloud review

By default read only `summary.md` (saves tokens). In the cases below, check the relevant parts of `transcript.txt` and tell the user how much you read.

- The summary is truncated (output length limit warning) or has collapsed into a timetable-like list. This tends to happen with long videos.
- A statement seems to say the opposite of what was meant, or names and terms look odd (speech recognition errors).
- You are summarizing a specific person's views. Verify quotes against the transcript.

For compilation or conversation videos, **first check whether there is more than one speaker.** Look at the description and chapters.

```bash
yt-dlp --js-runtimes node --skip-download --print "%(description)s" --print "%(chapters)j" "<url>"
```

Do not mix other participants' words into one person's views. If you inferred the speaker, say it is an inference. When a compilation overlaps with a standalone video, cover that content only once.

## 3. Deliverables

- Save the consolidated document in `~/yt-summary/` as Markdown. Write it, and your reply, in Korean.
- If there is a topic the user especially wants, write a separate document for it and include the key points in your reply. If they named no topic, do not ask; just write the consolidated document.
- Link the evidence with timestamps: `https://www.youtube.com/watch?v=<ID>&t=<seconds>s`.
- Keep the video's content separate from your own opinion. Mark figures and claims you have not verified as unverified.
