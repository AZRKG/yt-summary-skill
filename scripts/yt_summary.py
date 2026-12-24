"""YouTube -> transcript (local), with an optional local summary.

Usage:
  yt-summary <url> [<url> ...] [--auto] [--whisper] [--out DIR]
             [--whisper-model NAME]
             [--summary-model VALUE] [--summary-url URL] [--gpu N]
  yt-summary <url> --capture TIMES [--capture-model VALUE] [--out DIR]

--summary-model: caller (default) stops after the transcript, so whoever ran the
command writes the summary; local uses a model server you already have running
(Ollama, LM Studio, llama.cpp, ...); a model ID picks that model on it.
--summary-url (or YT_SUMMARY_URL) sets the server address; without it the usual
local ports are checked. This script never starts a model server, and the
transcript leaves this PC only if you point it at a remote address.

Manual subtitles first, otherwise Whisper large-v3-turbo (--whisper-model
large-v3 for the full model). --auto uses YouTube's auto
captions instead of Whisper: faster, but it garbles names and drops passages.
If Whisper is needed and the PC has several GPUs, it asks which one (or take
--gpu N); with one GPU, or CUDA_VISIBLE_DEVICES set, it does not ask.
--capture "12:34,1:02:03" is a separate run that saves the frames at those times,
plus 3x3 contact sheets, without transcribing. With --capture-model a running
local vision model picks the frames worth keeping.
Output is Korean on a Korean system and English otherwise; set YT_SUMMARY_LANG to
ko or en to override.
"""
import argparse
import base64
import functools
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HOME = Path.home()
YTDLP = HOME / ".local/bin/yt-dlp.exe"
TRANSCRIBE = HOME / "tools/whisper/transcribe.py"
# Appended, so a transcribe.py next to this file (the repository layout) wins.
sys.path.append(str(TRANSCRIBE.parent))
from transcribe import system_language  # noqa: E402

# Default ports: Ollama, LM Studio, llama.cpp/Strata/LocalAI, newer llama.cpp,
# KoboldCpp, Jan, vLLM.
PORTS = (11434, 1234, 8080, 9931, 5001, 1337, 8000)
CTX = 16384         # context requested from Ollama; other servers already fixed theirs
UNKNOWN_CTX = 8192  # assumed when the server does not report its context
MIN_CTX = 4096
MAX_OUTPUT = 3000
OVERHEAD = 1500     # system prompt and instructions
MAX_SHOTS = 27      # three 3x3 contact sheets

LANG = system_language()

STRINGS = {
    'ko': {
        'system': '당신은 영상 스크립트 분석가다. 스크립트에 있는 내용만 근거로 한국어로 답한다. 없는 사실, 숫자, 이름을 지어내지 않는다. 음성 인식 오류로 보여 확실하지 않은 고유명사는 (?)를 붙인다. 이름과 용어는 스크립트에 적힌 그대로 쓴다. 영문 표기를 붙이거나 네가 아는 지식으로 고치거나 반박하지 않는다.',
        'summary_prompt': """아래는 영상 '{title}' (채널: {channel}, 길이 {length})의 스크립트다.
다음 형식의 마크다운으로 정리하라.

## 한 줄 요약
## 핵심 내용
(5~8개 항목, 각 항목 끝에 근거 위치의 타임스탬프)
## 흐름
(영상 처음부터 끝까지를 최대 10개 구간으로 묶어, 구간마다 시작 타임스탬프와 한 문장)
## 수치·고유명사
(영상의 주장과 관련된 것만 최대 15개)
## 확인이 필요한 주장
(화자가 근거로 든 주장 중 따로 검증하면 좋은 것 최대 8개. 정답이나 대안은 쓰지 않는다)

타임스탬프([12:34] 또는 [1:02:03])는 아래에 적힌 것을 그대로 옮긴다. 지어내거나 바꾸지 않는다.

스크립트:
{text}""",
        'chunk_prompt': '다음 스크립트 구간의 핵심 내용, 수치, 고유명사를 최대 20개 항목으로, 구간 처음부터 마지막 줄까지 고르게 간추려라. 모든 항목은 근거가 된 줄 맨 앞의 타임스탬프([12:34] 또는 [1:02:03])를 그대로 옮겨 적으며 시작한다.\n\n',
        'combined_prompt': '아래 영상별 요약을 비교해 공통 주제, 서로 다른 주장, 종합 결론을 한국어 마크다운으로 정리하라.\n\n',
        'video_heading': '### 영상: ',
        'truncated': '> 주의: 출력 길이 한도에 걸려 뒷부분이 잘렸습니다.',
        'cut_notes': '> 주의: 일부 구간의 중간 요약이 잘려, 빠진 내용이 있을 수 있습니다.',
        'channel': '채널',
        'length': '길이',
        'source': '스크립트',
        'summary_model': '요약 모델',
        'link': '링크',
        'out_lang': '출력 언어',
        'lang_name': '한국어',
        'chapters': '챕터',
        'transcript': '스크립트',
        'manual_subs': '수동 자막 ({lang})',
        'auto_subs': '자동 자막 ({lang})',
        'ytdlp_failed': 'yt-dlp 실패: ',
        'using_whisper': '[stt] Whisper로 전사합니다',
        'empty_script': '스크립트가 비어 있습니다 (말소리가 없는 영상일 수 있음)',
        'script_log': '[script] {title} | {source} | {count}줄',
        'empty_answer': '모델이 빈 답을 돌려줬습니다',
        'chunking': '[llm] 길어서 {count}개로 나눠 요약합니다',
        'help_urls': '비우면 실행 후 붙여 넣기 (&가 든 링크는 이 방식으로)',
        'help_whisper': '자막을 무시하고 Whisper로 전사',
        'help_whisper_model': 'Whisper 모델 (기본: large-v3-turbo, 전체 모델은 large-v3)',
        'help_auto': '수동 자막이 없으면 유튜브 자동 자막 사용 (빠름, 부정확)',
        'help_out': '결과를 저장할 폴더',
        'input_urls': '유튜브 링크를 붙여 넣고 Enter (여러 개는 공백으로 구분): ',
        'no_urls': '링크가 없습니다',
        'time_caller': '[time] 스크립트 {stt:.0f}s (요약은 호출한 모델이 작성)',
        'combined_skipped': '[llm] 종합 입력이 너무 길어 종합 요약을 건너뜁니다',
        'time_local': '[time] 스크립트 {stt:.0f}s, 요약 {llm:.0f}s',
        'no_server': '켜져 있는 로컬 모델 서버를 찾지 못했습니다 (확인한 주소: {urls}). Ollama, LM Studio, llama-server 등을 먼저 켜거나 --summary-url로 주소를 지정하세요.',
        'no_match': "'{model}' 모델이 없습니다. 사용할 수 있는 모델: {models}",
        'ambiguous': '로컬 모델이 여러 개입니다. 하나를 골라 아래 명령으로 다시 실행하세요.',
        'choose_prompt': '번호를 입력하세요: ',
        'bad_choice': '잘못된 번호입니다',
        'using_server': '[llm] {url} 의 {model} 사용 (컨텍스트 {ctx})',
        'unknown_ctx': '[llm] 서버가 컨텍스트 길이를 알려 주지 않아 {ctx}로 가정합니다',
        'small_ctx': '컨텍스트 길이 {ctx}로는 요약할 수 없습니다. 서버의 컨텍스트 길이를 늘리세요.',
        'remote': '[llm] 주의: 스크립트가 이 PC 밖의 서버로 전송됩니다: {url}',
        'http_failed': '모델 서버 요청 실패: {error}',
        'help_model': 'caller(기본: 전사만, 요약은 호출한 모델), local(켜져 있는 로컬 모델 서버), 또는 그 서버의 모델 ID',
        'help_gpu': 'Whisper에 쓸 GPU 번호 (nvidia-smi 기준). GPU가 하나면 필요 없음',
        'video_failed': '[오류] {video}: {error}',
        'ambiguous_gpu': '사용할 GPU를 골라 아래 명령으로 다시 실행하세요.',
        'help_url': '모델 서버 주소 (예: http://127.0.0.1:11434). 지정하면 local로 동작',
        'help_capture': '이 시점들의 화면을 캡처 (예: "12:34,1:02:03"). 전사는 하지 않음',
        'help_capture_model': '로컬 비전 모델이 캡처를 선별: local 또는 모델 ID',
        'bad_time': '시간 형식이 잘못됐습니다: {value} (mm:ss 또는 h:mm:ss)',
        'no_ffmpeg': '캡처에는 ffmpeg이 필요합니다. 설치 후 다시 실행하세요.',
        'past_end': '[capture] 영상 길이를 넘는 시점은 건너뜁니다: {times}',
        'too_many': '[capture] 시점이 많아 앞의 {count}개만 캡처합니다',
        'no_vision': '이미지를 읽는 것으로 확인된 로컬 모델이 없습니다.',
        'ffmpeg_failed': 'ffmpeg 실패: {error}',
        'no_frames': '캡처할 화면이 없습니다.',
        'nothing_kept': '[capture] 남길 만한 화면이 없다고 판단했습니다',
        'pick_prompt': '이 이미지는 영상 캡처를 모은 3x3 격자이고, 번호는 {first}부터 {last}까지 왼쪽에서 오른쪽, 위에서 아래 순서다. 도표, 슬라이드, 자료 화면, 시연처럼 정보가 있는 칸의 번호만 쉼표로 답하라. 말하는 사람만 나오는 칸과 중복 화면은 빼라. 없으면 0만 답하라.',
        'check_prompt': '이 영상 화면에서 가장 큰 부분을 차지하는 것은 무엇인가? 웹페이지, 앱 화면, 슬라이드, 표, 문서가 화면 대부분이면 (구석에 작게 말하는 사람이 있어도) YES, 말하는 사람이 화면 대부분이면 NO. 첫 단어는 반드시 YES 또는 NO로 쓰고, 이어서 화면에 보이는 제목이나 서비스 이름을 넣어 내용을 한 문장으로 설명하라.',
    },
    'en': {
        'system': 'You analyze video transcripts. Answer in English, using only what the transcript says. Do not invent facts, figures or names. Mark names that look like speech recognition errors with (?). Keep names and terms as the transcript has them, romanized if needed. Do not correct or rebut the video from your own knowledge.',
        'summary_prompt': """Below is the transcript of the video '{title}' (channel: {channel}, length {length}).
Summarize it in English as Markdown in this format.

## One-line summary
## Key points
(5-8 bullet items; every bullet must end with the timestamp of its position in the video)
## Flow
(the whole video from start to end in at most 10 sections: each section's start timestamp and one sentence)
## Figures and names
(at most 15, only those relevant to the video's claims)
## Claims to verify
(at most 8 claims the speaker relies on that are worth checking; no answers or alternatives)

Copy timestamps ([12:34] or [1:02:03]) exactly as they are written below. Never invent or convert them.

Transcript:
{text}""",
        'chunk_prompt': 'List the key points, figures and names in this part of the transcript, in English, as at most 20 bullets spread evenly from its first line to its last. Start every bullet with the timestamp of the line it comes from, copied exactly ([12:34] or [1:02:03]).\n\n',
        'combined_prompt': 'Compare the video summaries below and write the shared themes, differing claims and overall conclusion as Markdown in English.\n\n',
        'video_heading': '### Video: ',
        'truncated': '> Note: the output length limit was reached, so the end is cut off.',
        'cut_notes': '> Note: some intermediate notes were cut off, so parts of the video may be missing.',
        'channel': 'Channel',
        'length': 'Length',
        'source': 'Transcript source',
        'summary_model': 'Summary model',
        'link': 'Link',
        'out_lang': 'Output language',
        'lang_name': 'English',
        'chapters': 'Chapters',
        'transcript': 'Transcript',
        'manual_subs': 'manual subtitles ({lang})',
        'auto_subs': 'auto captions ({lang})',
        'ytdlp_failed': 'yt-dlp failed: ',
        'using_whisper': '[stt] Transcribing with Whisper',
        'empty_script': 'The transcript is empty (the video may have no speech)',
        'script_log': '[script] {title} | {source} | {count} lines',
        'empty_answer': 'The model returned an empty answer',
        'chunking': '[llm] Long transcript: summarizing in {count} parts',
        'help_urls': 'leave empty to paste after starting (for links containing &)',
        'help_whisper': 'ignore subtitles and transcribe with Whisper',
        'help_whisper_model': 'Whisper model (default: large-v3-turbo; large-v3 for the full model)',
        'help_auto': 'use YouTube auto captions if there are no manual subtitles (faster, less accurate)',
        'help_out': 'output folder',
        'input_urls': 'Paste YouTube links and press Enter (separate several with spaces): ',
        'no_urls': 'no links given',
        'time_caller': '[time] transcript {stt:.0f}s (the calling model writes the summary)',
        'combined_skipped': '[llm] Combined input is too long; skipping the combined summary',
        'time_local': '[time] transcript {stt:.0f}s, summary {llm:.0f}s',
        'no_server': 'No running local model server found (checked: {urls}). Start Ollama, LM Studio, llama-server or similar first, or pass --summary-url.',
        'no_match': "no model '{model}'. Available models: {models}",
        'ambiguous': 'Several local models are available. Pick one and rerun with one of these commands.',
        'choose_prompt': 'Enter a number: ',
        'bad_choice': 'invalid number',
        'using_server': '[llm] Using {model} at {url} (context {ctx})',
        'unknown_ctx': '[llm] The server does not report its context length; assuming {ctx}',
        'small_ctx': 'A context of {ctx} is too small to summarize. Raise the context length on the server.',
        'remote': '[llm] Note: the transcript is sent to a server outside this PC: {url}',
        'http_failed': 'model server request failed: {error}',
        'help_model': 'caller (default: transcript only, the calling model summarizes), local (a running local model server), or a model ID on that server',
        'help_gpu': 'GPU for Whisper, numbered as in nvidia-smi; not needed with one GPU',
        'video_failed': '[error] {video}: {error}',
        'ambiguous_gpu': 'Choose a GPU and run again with one of these commands.',
        'help_url': 'model server address (e.g. http://127.0.0.1:11434); implies local',
        'help_capture': 'capture the frames at these times (e.g. "12:34,1:02:03"); no transcription',
        'help_capture_model': 'a local vision model picks the captures: local or a model ID',
        'bad_time': 'not a time: {value} (use mm:ss or h:mm:ss)',
        'no_ffmpeg': 'captures need ffmpeg; install it and run again',
        'past_end': '[capture] skipping times past the end of the video: {times}',
        'too_many': '[capture] too many times; capturing only the first {count}',
        'no_vision': 'no local model that is confirmed to read images',
        'ffmpeg_failed': 'ffmpeg failed: {error}',
        'no_frames': 'there is nothing to capture',
        'nothing_kept': '[capture] no frame looked worth keeping',
        'pick_prompt': 'This is a 3x3 grid of video frames, numbered {first} to {last} from left to right, top to bottom. Answer with only the numbers, comma separated, of the cells that carry information: charts, slides, documents, demonstrations. Leave out cells that only show a person talking, and duplicates. Answer 0 if there are none.',
        'check_prompt': 'What fills most of this video frame? Answer YES if a web page, app screen, slide, table or document fills most of it (even with a small speaker in a corner), NO if a person talking fills most of it. Start with exactly YES or NO, then describe the content in one sentence, naming the title or product shown.',
    },
}


def tr(key, **values):
    text = STRINGS[LANG][key]
    return text.format(**values) if values else text


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def clean_url(url):
    """Unwrap google.com/url?...&url=<target> redirect links."""
    p = urllib.parse.urlparse(url)
    if "google." in p.netloc and p.path == "/url":
        q = urllib.parse.parse_qs(p.query)
        return (q.get("url") or q.get("q") or [url])[0]
    return url


def short_url(url):
    """A YouTube link without "&": shells other than PowerShell run the .cmd, which cuts there."""
    url = clean_url(url)
    m = re.search(r"(?:youtu\.be/|[?&]v=|/shorts/|/live/)([\w-]{11})", url)
    return f"https://youtu.be/{m[1]}" if m else url


def clock(sec):
    sec = int(sec)
    h, m, s = sec // 3600, sec // 60 % 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def ytdlp(*args):
    cmd = [str(YTDLP), "--js-runtimes", "node", "--no-playlist", "--encoding", "utf-8", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(tr("ytdlp_failed") + r.stderr.strip()[-600:])
    return r.stdout


def pick_subtitle(info, use_auto):
    """Return (lang, is_auto) or None."""
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    orig = (info.get("language") or "").split("-")[0]
    for want in [orig, LANG, "en", "ko"]:
        for lang in manual:
            if want and lang.split("-")[0] == want:
                return lang, False
    if not use_auto:
        return None
    # "-orig" marks the untranslated auto track; other auto tracks are machine translations.
    for lang in auto:
        if lang.endswith("-orig"):
            return lang, True
    if orig and orig in auto:
        return orig, True
    return None


def from_subtitle(url, lang, is_auto, work):
    ytdlp("--skip-download", "--write-auto-subs" if is_auto else "--write-subs",
          "--sub-langs", lang, "--sub-format", "json3", "-o", str(work / "sub.%(ext)s"), url)
    files = list(work.glob("sub*.json3"))
    if not files:
        return []
    segs = []
    for ev in json.loads(files[0].read_text(encoding="utf-8")).get("events", []):
        text = "".join(s.get("utf8", "") for s in ev.get("segs", []))
        text = " ".join(text.split())
        if text:
            segs.append((ev.get("tStartMs", 0) / 1000, text))
    return segs


def choose_gpu(wanted, rerun):
    """Let transcribe.py pick the GPU before any audio is downloaded."""
    cmd = [sys.executable, str(TRANSCRIBE), "--check-gpu"]
    if wanted is not None:
        cmd += ["--gpu", wanted]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if r.returncode == 3:  # several GPUs and nobody to ask
        log(tr("ambiguous_gpu"))
        for index in r.stdout.split():
            log(f"  yt-summary {rerun} --gpu {index}")
        sys.exit(2)
    if r.returncode:
        sys.exit(r.returncode)
    return r.stdout.strip() or None


def from_whisper(url, work, lang, gpu, model):
    ytdlp("-f", "bestaudio/best", "-o", str(work / "audio.%(ext)s"), url)
    audio = next(p for p in work.glob("audio.*") if p.suffix not in (".part", ".txt", ".srt", ".tsv"))
    cmd = [sys.executable, str(TRANSCRIBE), str(audio), "--out", str(work), "--model", model]
    if lang:
        cmd += ["--lang", lang]
    if gpu is not None:
        cmd += ["--gpu", gpu]
    subprocess.run(cmd, check=True)
    rows = (work / "audio.tsv").read_text(encoding="utf-8").splitlines()[1:]
    return [(float(r.split("\t")[0]), r.split("\t", 2)[2]) for r in rows if r.strip()]


def paragraphs(segs, span=30):
    """Merge segments into ~30s lines so timestamps cost few tokens."""
    out, start, buf = [], None, []
    for t, text in segs:
        if start is None:
            start = t
        elif t - start >= span:
            out.append(f"[{clock(start)}] {' '.join(buf)}")
            start, buf = t, []
        buf.append(text)
    if buf:
        out.append(f"[{clock(start)}] {' '.join(buf)}")
    return out


def fetch(url, out_root, force_whisper, use_auto, pick_gpu, whisper_model):
    info = json.loads(ytdlp("-J", "--skip-download", url))
    work = out_root / info["id"]
    work.mkdir(parents=True, exist_ok=True)
    for old in [*work.glob("sub*"), *work.glob("audio*")]:
        old.unlink()
    segs, source = [], ""
    pick = None if force_whisper else pick_subtitle(info, use_auto)
    if pick:
        lang, is_auto = pick
        segs = from_subtitle(url, lang, is_auto, work)
        source = tr("auto_subs" if is_auto else "manual_subs", lang=lang)
    if not segs:
        gpu = pick_gpu()
        log(tr("using_whisper"))
        segs = from_whisper(url, work, (info.get("language") or "").split("-")[0], gpu, whisper_model)
        source = f"Whisper {whisper_model}"
    if not segs:
        raise RuntimeError(tr("empty_script"))
    lines = paragraphs(segs)
    length = clock(info.get("duration") or 0)
    head = [f"# {info.get('title', info['id'])}", f"- {tr('channel')}: {info.get('channel', '?')}",
            f"- {tr('length')}: {length}", f"- {tr('source')}: {source}", f"- {tr('link')}: {url}",
            f"- {tr('out_lang')}: {tr('lang_name')}"]
    chapters = info.get("chapters") or []
    if chapters:
        head += ["", f"## {tr('chapters')}", *(f"- [{clock(c['start_time'])}] {c['title']}" for c in chapters)]
    (work / "transcript.txt").write_text("\n".join([*head, "", f"## {tr('transcript')}", *lines]) + "\n",
                                         encoding="utf-8")
    log(tr("script_log", title=info["title"], source=source, count=len(lines)))
    return {"url": url, "work": work, "title": info.get("title", info["id"]),
            "channel": info.get("channel", "?"), "length": length,
            "source": source, "lines": lines}


def request(url, body=None, timeout=900):
    """GET or POST JSON. Proxies are bypassed: the server is normally on this PC."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def probe(url):
    """GET a JSON object, or None if nothing sensible answers."""
    try:
        r = request(url, timeout=2)
    except (OSError, ValueError, http.client.HTTPException):
        return None
    return r if isinstance(r, dict) else None


def probe_has(url, key):
    return key in (probe(url) or {})


def base_url(url):
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    return url.removesuffix("/v1")


def list_models(base):
    """Return [(base, kind, model_id)] for one address. Only lists; loads nothing."""
    # llama.cpp and KoboldCpp imitate parts of Ollama's API, so rule them out first.
    ollama = (isinstance((probe(base + "/api/version") or {}).get("version"), str)
              and not probe_has(base + "/api/extra/version", "version")
              and not probe_has(base + "/props", "default_generation_settings"))
    if ollama:
        tags = (probe(base + "/api/tags") or {}).get("models")
        # Ollama also lists cloud models, which would send the transcript off this PC.
        kind, ids = "ollama", [m.get("name") for m in tags or [] if isinstance(m, dict)
                               and not (m.get("remote_host") or m.get("remote_model")
                                        or str(m.get("name")).endswith(("-cloud", ":cloud")))]
    else:
        data = (probe(base + "/v1/models") or {}).get("data")
        kind, ids = "openai", [m.get("id") for m in data if isinstance(m, dict)] if isinstance(data, list) else []
    skip = ("embed", "rerank", "whisper", "bge-", "minilm")
    # The name ends up in a command the user pastes: allow no shell syntax.
    return [(base, kind, i) for i in ids if isinstance(i, str) and not any(w in i.lower() for w in skip)
            and re.fullmatch(r"[\w.:/\\@+ ()\[\],=~-]+", short_name(i))]


def short_name(model):
    """llama.cpp reports a file path as the model ID; show only the file name."""
    return re.split(r"[\\/]", model)[-1] if model.lower().endswith(".gguf") else model


def context_size(base, kind, model):
    """Context length in tokens, or None if the server does not say."""
    try:
        if kind == "ollama":
            # Ollama takes the context per request, so ask for CTX up to the model's limit.
            info = request(base + "/api/show", {"model": model}, timeout=30).get("model_info") or {}
            limit = next((v for k, v in info.items() if k.endswith(".context_length")), CTX)
            return min(CTX, int(limit))
        props = probe(base + "/props")  # llama.cpp
        if props and "default_generation_settings" in props:
            return int(props["default_generation_settings"]["n_ctx"]) or None  # 0: not known
        for m in (probe(base + "/api/v1/models") or {}).get("models", []):  # LM Studio
            if model in (m.get("key"), m.get("id")):
                loaded = m.get("loaded_instances") or []
                # Not loaded yet: the load-time context is unknown, not the model's maximum.
                return int(loaded[0]["config"]["context_length"]) if loaded else None
        for m in (probe(base + "/v1/models") or {}).get("data", []):  # vLLM
            if m.get("id") == model and m.get("max_model_len"):
                return int(m["max_model_len"])
        kobold = probe(base + "/api/extra/true_max_context_length")  # KoboldCpp
        if kobold:
            return int(kobold["value"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException):
        pass
    return None


class Server:
    def __init__(self, base, kind, model):
        self.base, self.kind, self.model = base, kind, model
        ctx = context_size(base, kind, model)
        self.guessed = ctx is None
        if self.guessed:
            log(tr("unknown_ctx", ctx=UNKNOWN_CTX))
        self.set_ctx(ctx or UNKNOWN_CTX)

    def set_ctx(self, ctx):
        self.ctx = ctx
        if self.ctx < MIN_CTX:
            raise RuntimeError(tr("small_ctx", ctx=self.ctx))
        self.max_output = min(MAX_OUTPUT, self.ctx // 4)
        self.max_input = self.ctx - self.max_output - OVERHEAD

    def reload_ctx(self):
        """LM Studio reports the context only once the model is loaded, so load it and ask again."""
        if not self.guessed:
            return
        self.guessed = False
        try:
            self.ask("OK", 16)
        except RuntimeError:
            pass  # only the load matters here
        ctx = context_size(self.base, self.kind, self.model)
        if ctx:
            self.set_ctx(ctx)

    def tokens(self, text):
        """Rough upper estimate; not every server can tokenize."""
        return len(text.encode("utf-8")) // 3 + 8

    def post(self, path, body, optional):
        # Some servers reject the extra fields that turn thinking off: drop one, then all.
        drops = list(dict.fromkeys([(), *((k,) for k in reversed(optional)), optional]))
        try:
            for drop in drops:
                try:
                    return request(self.base + path, {k: v for k, v in body.items() if k not in drop})
                except urllib.error.HTTPError as e:
                    if e.code not in (400, 422) or drop == drops[-1]:
                        raise
        except (OSError, ValueError, http.client.HTTPException) as e:
            detail = e.read().decode("utf-8", "replace")[:300] if isinstance(e, urllib.error.HTTPError) else ""
            raise RuntimeError(tr("http_failed", error=f"{e} {detail}".strip())) from e

    def ask(self, prompt, max_output=None, image=None):
        limit = max_output or self.max_output
        messages = [{"role": "system", "content": tr("system")}, {"role": "user", "content": prompt}]
        if image is not None:  # a JPEG; the two APIs carry it differently
            data = base64.b64encode(Path(image).read_bytes()).decode("ascii")
            if self.kind == "ollama":
                messages = [{"role": "user", "content": prompt, "images": [data]}]
            else:
                messages = [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}]}]
        if self.kind == "ollama":
            r = self.post("/api/chat", {
                "model": self.model, "messages": messages, "stream": False, "think": False,
                "options": {"num_ctx": self.ctx, "num_predict": limit, "temperature": 0.3}}, ("think",))
            message, reason = r.get("message") or {}, r.get("done_reason")
        else:
            r = self.post("/v1/chat/completions", {
                "model": self.model, "messages": messages, "max_tokens": limit, "temperature": 0.3,
                "stream": False,
                # LM Studio ignores chat_template_kwargs and needs reasoning_effort.
                "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"},
                ("chat_template_kwargs", "reasoning_effort"))
            choice = r["choices"][0]
            message, reason = choice.get("message") or {}, choice.get("finish_reason")
        text = re.sub(r"(?s)<think>.*?(</think>|$)", "", message.get("content") or "").strip()
        if not text:
            raise RuntimeError(tr("empty_answer"))
        if reason == "length":
            text += "\n\n" + tr("truncated")
        return text


def has_vision(base, kind, model):
    """True only if the server says the model reads images: a text model may just invent an answer."""
    try:
        if kind == "ollama":
            return "vision" in (request(base + "/api/show", {"model": model}, timeout=30).get("capabilities") or [])
        props = probe(base + "/props")  # llama.cpp
        if props and "modalities" in props:
            return bool(props["modalities"].get("vision"))
        for m in (probe(base + "/api/v1/models") or {}).get("models", []):  # LM Studio
            if model in (m.get("key"), m.get("id")):
                return bool((m.get("capabilities") or {}).get("vision"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException):
        pass
    return False


def choose_server(url, model, rerun, flag="--summary-model", accept=None):
    """Pick one (base, kind, model_id), asking the user when there are several."""
    bases = [base_url(url)] if url else [f"http://127.0.0.1:{p}" for p in PORTS]
    found = [c for b in bases for c in list_models(b)]
    if not found:
        sys.exit(tr("no_server", urls=", ".join(bases)))
    if model:
        matches = [c for c in found if model in (c[2], short_name(c[2]))]
        if not matches:
            sys.exit(tr("no_match", model=model, models=", ".join(short_name(c[2]) for c in found)))
        found = matches
    if accept:
        found = [c for c in found if accept(*c)]
        if not found:
            sys.exit(tr("no_vision"))
    if len(found) == 1:
        return found[0]
    answer = None
    if sys.stdin and sys.stdin.isatty():
        for n, (base, _, name) in enumerate(found, 1):
            log(f"  {n}. {short_name(name)}  ({base})")
        try:
            answer = input(tr("choose_prompt")).strip()
        except EOFError:  # Windows reports the null device as a terminal
            log("")
    if answer is not None:
        if not (answer.isdigit() and 1 <= int(answer) <= len(found)):
            sys.exit(tr("bad_choice"))
        return found[int(answer) - 1]
    log(tr("ambiguous"))
    for base, _, name in found:
        log(f'  yt-summary {rerun} --summary-url {base} {flag} "{short_name(name)}"')
    sys.exit(2)


def split(llm, lines):
    chunks, buf, used = [], [], 0
    for line in lines:
        n = llm.tokens(line)
        if buf and used + n > llm.max_input:
            chunks.append("\n".join(buf))
            buf, used = [], 0
        buf.append(line)
        used += n
    chunks.append("\n".join(buf))
    return chunks


def summarize(llm, v):
    chunks = split(llm, v["lines"])
    cut = False
    if len(chunks) == 1:
        text = chunks[0]
    else:
        log(tr("chunking", count=len(chunks)))
        # The partial summaries together must still fit into the final request.
        # Too many notes for one request are condensed again, in as many rounds as it takes.
        each = max(256, min(llm.max_output, llm.max_input // len(chunks)))
        while len(chunks) > 1:
            notes = [llm.ask(tr("chunk_prompt") + c, each) for c in chunks]
            cut = cut or any(n.endswith(tr("truncated")) for n in notes)
            merged = split(llm, "\n\n".join(notes).split("\n"))
            if len(merged) >= len(chunks):  # not getting shorter
                raise RuntimeError(tr("small_ctx", ctx=llm.ctx))
            chunks = merged
        text = chunks[0]
    summary = llm.ask(tr("summary_prompt", title=v["title"], channel=v["channel"],
                         length=v["length"], text=text))
    return summary + "\n\n" + tr("cut_notes") if cut else summary


def parse_times(text):
    """'12:34, [1:02:03]' -> seconds, without duplicates."""
    times = []
    for part in re.split(r"[,\s]+", text.strip()):
        if not part:
            continue
        m = re.fullmatch(r"\[?(?:(\d+):)?(\d+):([0-5]\d)\]?", part)
        if not m:
            sys.exit(tr("bad_time", value=part))
        times.append(int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3]))
    return list(dict.fromkeys(times))


def ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(tr("ffmpeg_failed", error=r.stderr.strip()[-600:]))


def contact_sheet(frames, first, path):
    """Put up to nine frames into one 1278x720 image, each labelled with its number."""
    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/arial.ttf"
    inputs, chains = [], []
    for i, frame in enumerate(frames):
        inputs += ["-i", str(frame)]
        chain = (f"[{i}:v]scale=426:240:force_original_aspect_ratio=decrease,"
                 "pad=426:240:(ow-iw)/2:(oh-ih)/2,setsar=1")
        if font.exists():  # without it the position in the grid still tells the number
            escaped = font.as_posix().replace(":", "\\:")
            chain += (f",drawtext=fontfile='{escaped}':text='{first + i}':x=8:y=8:"
                      "fontsize=30:fontcolor=white:box=1:boxcolor=black@0.7")
        chains.append(f"{chain}[v{i}]")
    joined = "".join(f"[v{i}]" for i in range(len(frames)))
    graph = ";".join(chains) + f";{joined}concat=n={len(frames)}:v=1,tile=3x3[sheet]"
    ffmpeg(*inputs, "-filter_complex", graph, "-map", "[sheet]", "-frames:v", "1", "-q:v", "3", str(path))


def take_frames(url, times, out_root):
    """Download the video once, save a frame per time, delete the video. Return (dir, [(sec, path)], new paths)."""
    info = json.loads(ytdlp("-J", "--skip-download", url))
    duration = info.get("duration")
    if duration:
        late = [t for t in times if t >= duration]
        if late:
            log(tr("past_end", times=", ".join(clock(t) for t in late)))
            times = [t for t in times if t < duration]
    if len(times) > MAX_SHOTS:
        log(tr("too_many", count=MAX_SHOTS))
        times = times[:MAX_SHOTS]
    if not times:
        sys.exit(tr("no_frames"))
    folder = out_root / info["id"] / "captures"
    folder.mkdir(parents=True, exist_ok=True)
    frames, new = [], set()
    with tempfile.TemporaryDirectory(dir=folder) as tmp:  # removed even if something fails
        ytdlp("-f", "bv*[height<=720]/b[height<=720]", "-o", str(Path(tmp) / "video.%(ext)s"), url)
        video = next(p for p in Path(tmp).glob("video.*") if p.suffix != ".part")
        for t in sorted(times):
            path = folder / f"{t // 3600:02d}-{t // 60 % 60:02d}-{t % 60:02d}.jpg"
            if not path.exists():
                new.add(path)
            ffmpeg("-ss", str(t), "-i", str(video), "-frames:v", "1", "-q:v", "2", str(path))
            if path.exists():
                frames.append((t, path))
    if not frames:
        sys.exit(tr("no_frames"))
    return folder, frames, new


def capture(url, times, out_root, llm):
    folder, frames, new = take_frames(url, times, out_root)
    for old in folder.glob("sheet*.jpg"):
        old.unlink()
    sheets = []
    for start in range(0, len(frames), 9):
        path = folder / f"sheet{start // 9 + 1}.jpg"
        contact_sheet([p for _, p in frames[start:start + 9]], start + 1, path)
        sheets.append((start + 1, path))
    if llm is None:  # the calling model looks at the sheets first
        for first, sheet in sheets:
            print(sheet)
            for n, (t, path) in enumerate(frames[first - 1:first + 8], first):
                print(f"  {n}  [{clock(t)}]  {path}")
        return

    kept = []
    try:
        for first, sheet in sheets:
            last = min(first + 8, len(frames))
            answer = llm.ask(tr("pick_prompt", first=first, last=last), 200, sheet)
            for n in sorted({int(x) for x in re.findall(r"\d+", answer.split("\n\n")[0]) if first <= int(x) <= last}):
                t, path = frames[n - 1]
                reply = llm.ask(tr("check_prompt"), 200, path)
                if reply.lstrip(" *\"'").upper().startswith("YES"):
                    kept.append((t, path, " ".join(reply.lstrip(" *\"'")[3:].lstrip(" .,:-*").split())))
    except BaseException:  # Ctrl+C too: do not leave frames nobody picked
        for path in [*new, *(s for _, s in sheets)]:
            path.unlink(missing_ok=True)
        raise
    keep = {path for _, path, _ in kept}
    for path in [*(p for p in new if p not in keep), *(s for _, s in sheets)]:
        path.unlink(missing_ok=True)
    if not kept:
        log(tr("nothing_kept"))
    for t, path, text in kept:
        print(f"[{clock(t)}]  {path}  {text}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("urls", nargs="*", help=tr("help_urls"))
    ap.add_argument("--whisper", action="store_true", help=tr("help_whisper"))
    ap.add_argument("--whisper-model", default="large-v3-turbo", help=tr("help_whisper_model"))
    ap.add_argument("--auto", action="store_true", help=tr("help_auto"))
    ap.add_argument("--out", default=str(HOME / "yt-summary"), help=tr("help_out"))
    ap.add_argument("--summary-model", default="caller", help=tr("help_model"))
    ap.add_argument("--summary-url", help=tr("help_url"))
    ap.add_argument("--gpu", help=tr("help_gpu"))
    ap.add_argument("--capture", help=tr("help_capture"))
    ap.add_argument("--capture-model", help=tr("help_capture_model"))
    args = ap.parse_args()
    out_root = Path(args.out)
    if args.capture_model and args.capture is None:
        ap.error("--capture-model needs --capture")
    if args.capture is not None:
        if len(args.urls) != 1:
            ap.error("--capture takes exactly one URL")
        times = parse_times(args.capture)
        if not shutil.which("ffmpeg"):
            sys.exit(tr("no_ffmpeg"))
        llm = None
        if args.capture_model:  # settle the model before downloading anything
            url = args.summary_url or os.environ.get("YT_SUMMARY_URL")
            wanted = None if args.capture_model == "local" else args.capture_model
            rerun = f'"{short_url(args.urls[0])}" --capture "{",".join(map(clock, times))}" --out "{args.out}"'
            llm = Server(*choose_server(url, wanted, rerun, "--capture-model", has_vision))
            if urllib.parse.urlparse(llm.base).hostname not in ("127.0.0.1", "localhost", "::1"):
                log(tr("remote", url=llm.base))
        capture(clean_url(args.urls[0]), times, out_root, llm)
        return
    if not args.urls:
        args.urls = input(tr("input_urls")).split()
    if not args.urls:
        ap.error(tr("no_urls"))
    rerun = " ".join([*(f'"{short_url(u)}"' for u in args.urls), *(["--auto"] if args.auto else []),
                      *(["--whisper"] if args.whisper else []), f'--whisper-model "{args.whisper_model}"',
                      f'--out "{args.out}"'])
    llm = None
    if args.summary_model != "caller" or args.summary_url:
        # Settle the server before downloading anything from YouTube.
        wanted = None if args.summary_model in ("caller", "local") else args.summary_model
        url = args.summary_url or os.environ.get("YT_SUMMARY_URL")
        llm = Server(*choose_server(url, wanted, rerun + (f" --gpu {args.gpu}" if args.gpu else "")))
        if urllib.parse.urlparse(llm.base).hostname not in ("127.0.0.1", "localhost", "::1"):
            log(tr("remote", url=llm.base))
        log(tr("using_server", url=llm.base, model=short_name(llm.model), ctx=llm.ctx))

    t0 = time.time()
    # All transcripts first, then the summaries.
    if llm is not None:  # a rerun for the GPU must keep the server already chosen
        rerun += f' --summary-url {llm.base} --summary-model "{short_name(llm.model)}"'
    pick_gpu = functools.lru_cache(maxsize=None)(lambda: choose_gpu(args.gpu, rerun))  # ask once
    videos, failed = [], 0
    for u in args.urls:
        try:
            videos.append(fetch(clean_url(u), out_root, args.whisper, args.auto, pick_gpu, args.whisper_model))
        except Exception as e:  # report it and go on with the other videos
            log(tr("video_failed", video=u, error=e))
            failed += 1
    t1 = time.time()
    if llm is None:
        for v in videos:
            print(v["work"] / "transcript.txt")
        log(tr("time_caller", stt=t1 - t0))
        sys.exit(1 if failed else 0)
    if videos:
        try:
            llm.reload_ctx()  # only now: loading the model earlier would take VRAM from Whisper
        except RuntimeError as e:  # the transcripts are done: say where they are
            for v in videos:
                print(v["work"] / "transcript.txt")
            sys.exit(str(e))
    results = []
    for v in videos:
        try:
            body = summarize(llm, v)
        except Exception as e:
            log(tr("video_failed", video=v["url"], error=e))
            failed += 1
            continue
        path = v["work"] / "summary.md"
        head = [f"# {v['title']}", "", f"- {tr('channel')}: {v['channel']}", f"- {tr('length')}: {v['length']}",
                f"- {tr('source')}: {v['source']}", f"- {tr('summary_model')}: {short_name(llm.model)}",
                f"- {tr('link')}: {v['url']}", f"- {tr('out_lang')}: {tr('lang_name')}"]
        path.write_text("\n".join([*head, "", body]) + "\n", encoding="utf-8")
        results.append((v, body))
        print(path)
    if len(results) > 1:
        joined = "\n\n".join(f"{tr('video_heading')}{v['title']}\n{b}" for v, b in results)
        if llm.tokens(joined) > llm.max_input:
            log(tr("combined_skipped"))
        else:
            path = out_root / f"combined-{time.strftime('%Y%m%d-%H%M%S')}.md"
            try:
                path.write_text(llm.ask(tr("combined_prompt") + joined) + "\n", encoding="utf-8")
                print(path)
            except Exception as e:  # the per-video summaries are already saved
                log(tr("video_failed", video=path.name, error=e))
                failed += 1
    log(tr("time_local", stt=t1 - t0, llm=time.time() - t1))
    if failed:
        sys.exit(1)


def run():
    try:
        main()
    except (RuntimeError, OSError, http.client.HTTPException) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    run()
