"""YouTube -> transcript (local), with an optional local summary.

Usage:
  yt-summary <url> [<url> ...] [--auto] [--whisper] [--out DIR] [--summary-model VALUE]

--summary-model: caller (default) stops after the transcript, so whoever ran the
command writes the summary; local uses the built-in Qwen3.5-9B; a .gguf path uses
that model. No cloud API is called from this script.

Manual subtitles first, otherwise Whisper large-v3. --auto uses YouTube's auto
captions instead of Whisper: faster, but it garbles names and drops passages.
Runs on GPU 0 unless CUDA_VISIBLE_DEVICES says otherwise.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HOME = Path.home()
YTDLP = HOME / ".local/bin/yt-dlp.exe"
TRANSCRIBE = HOME / "tools/whisper/transcribe.py"
LLAMA = HOME / "AppData/Local/llama.cpp/llama-server.exe"
MODEL = HOME / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"

CTX = 16384
MAX_INPUT = 11000  # transcript tokens per request; the rest of CTX is prompt + answer
MAX_OUTPUT = 3000

SYSTEM = (
    "당신은 영상 스크립트 분석가다. 스크립트에 있는 내용만 근거로 한국어로 답한다. "
    "없는 사실, 숫자, 이름을 지어내지 않는다. 음성 인식 오류로 보여 확실하지 않은 "
    "고유명사는 (?)를 붙인다. 이름과 용어는 스크립트에 적힌 그대로 쓴다. 영문 표기를 붙이거나 "
    "네가 아는 지식으로 고치거나 반박하지 않는다."
)

SUMMARY_PROMPT = """아래는 영상 '{title}' (채널: {channel}, 길이 {length})의 스크립트다.
다음 형식의 마크다운으로 정리하라.

## 한 줄 요약
## 핵심 내용
(5~8개 항목, 각 항목 끝에 근거 위치 [mm:ss])
## 흐름
(구간별 [mm:ss] 시작 시각과 내용)
## 수치·고유명사
(영상의 주장과 관련된 것만)
## 확인이 필요한 주장
(화자가 근거로 든 주장 중 따로 검증하면 좋은 것. 정답이나 대안은 쓰지 않는다)

스크립트:
{text}"""


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def clean_url(url):
    """Unwrap google.com/url?...&url=<target> redirect links."""
    p = urllib.parse.urlparse(url)
    if "google." in p.netloc and p.path == "/url":
        q = urllib.parse.parse_qs(p.query)
        return (q.get("url") or q.get("q") or [url])[0]
    return url


def clock(sec):
    sec = int(sec)
    h, m, s = sec // 3600, sec // 60 % 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def ytdlp(*args):
    cmd = [str(YTDLP), "--js-runtimes", "node", "--no-playlist", "--encoding", "utf-8", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError("yt-dlp 실패: " + r.stderr.strip()[-600:])
    return r.stdout


def pick_subtitle(info, use_auto):
    """Return (lang, is_auto) or None."""
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    orig = (info.get("language") or "").split("-")[0]
    for want in [orig, "ko", "en"]:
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


def from_whisper(url, work, lang):
    ytdlp("-f", "bestaudio/best", "-o", str(work / "audio.%(ext)s"), url)
    audio = next(p for p in work.glob("audio.*") if p.suffix not in (".part", ".txt", ".srt", ".tsv"))
    cmd = [sys.executable, str(TRANSCRIBE), str(audio), "--out", str(work)]
    if lang:
        cmd += ["--lang", lang]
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


def fetch(url, out_root, force_whisper, use_auto):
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
        source = f"{'자동' if is_auto else '수동'} 자막 ({lang})"
    if not segs:
        log("[stt] Whisper로 전사합니다")
        segs = from_whisper(url, work, (info.get("language") or "").split("-")[0])
        source = "Whisper large-v3"
    if not segs:
        raise RuntimeError("스크립트가 비어 있습니다 (말소리가 없는 영상일 수 있음)")
    lines = paragraphs(segs)
    length = clock(info.get("duration") or 0)
    head = [f"# {info.get('title', info['id'])}", f"- 채널: {info.get('channel', '?')}",
            f"- 길이: {length}", f"- 스크립트: {source}", f"- 링크: {url}"]
    chapters = info.get("chapters") or []
    if chapters:
        head += ["", "## 챕터", *(f"- [{clock(c['start_time'])}] {c['title']}" for c in chapters)]
    (work / "transcript.txt").write_text("\n".join([*head, "", "## 스크립트", *lines]) + "\n",
                                         encoding="utf-8")
    log(f"[script] {info['title']} | {source} | {len(lines)}줄")
    return {"url": url, "work": work, "title": info.get("title", info["id"]),
            "channel": info.get("channel", "?"), "length": length,
            "source": source, "lines": lines}


class Llama:
    def __init__(self, model, log_path):
        self.model = model
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log_path = log_path

    def __enter__(self):
        env = dict(os.environ)
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        self.logf = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [str(LLAMA), "-m", str(self.model), "-c", str(CTX), "-np", "1", "-fa", "on",
             "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--host", "127.0.0.1", "--port", str(self.port)],
            stdout=self.logf, stderr=subprocess.STDOUT, env=env)
        deadline = time.time() + 180
        while time.time() < deadline and self.proc.poll() is None:
            try:
                self.get("/health")
                return self
            except OSError:
                time.sleep(1)
        self.__exit__()
        raise RuntimeError(f"llama-server가 뜨지 않았습니다. 로그: {self.log_path}")

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait(timeout=30)
        self.logf.close()

    def get(self, path, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read().decode("utf-8"))

    def tokens(self, text):
        return len(self.get("/tokenize", {"content": text})["tokens"])

    def ask(self, prompt):
        r = self.get("/v1/chat/completions", {
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "max_tokens": MAX_OUTPUT, "temperature": 0.3,
            "chat_template_kwargs": {"enable_thinking": False}})
        choice = r["choices"][0]
        text = (choice["message"].get("content") or "").strip()
        if not text:
            raise RuntimeError("모델이 빈 답을 돌려줬습니다")
        if choice.get("finish_reason") == "length":
            text += "\n\n> 주의: 출력 길이 한도에 걸려 뒷부분이 잘렸습니다."
        return text


def split(llm, lines):
    chunks, buf, used = [], [], 0
    for line in lines:
        n = llm.tokens(line) + 1
        if buf and used + n > MAX_INPUT:
            chunks.append("\n".join(buf))
            buf, used = [], 0
        buf.append(line)
        used += n
    chunks.append("\n".join(buf))
    return chunks


def summarize(llm, v):
    chunks = split(llm, v["lines"])
    if len(chunks) == 1:
        text = chunks[0]
    else:
        log(f"[llm] 길어서 {len(chunks)}개로 나눠 요약합니다")
        text = "\n\n".join(llm.ask(
            "다음 스크립트 구간의 핵심 내용, 수치, 고유명사를 [mm:ss]와 함께 항목으로 간추려라.\n\n" + c)
            for c in chunks)
    return llm.ask(SUMMARY_PROMPT.format(title=v["title"], channel=v["channel"],
                                         length=v["length"], text=text))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("urls", nargs="*", help="비우면 실행 후 붙여 넣기 (&가 든 링크는 이 방식으로)")
    ap.add_argument("--whisper", action="store_true", help="자막을 무시하고 Whisper로 전사")
    ap.add_argument("--auto", action="store_true", help="수동 자막이 없으면 유튜브 자동 자막 사용 (빠름, 부정확)")
    ap.add_argument("--out", default=str(HOME / "yt-summary"))
    ap.add_argument("--summary-model", default="caller",
                    help="caller(기본: 전사만, 요약은 호출한 모델), local(Qwen3.5-9B), 또는 .gguf 경로")
    args = ap.parse_args()
    out_root = Path(args.out)
    if not args.urls:
        args.urls = input("유튜브 링크를 붙여 넣고 Enter (여러 개는 공백으로 구분): ").split()
    if not args.urls:
        ap.error("링크가 없습니다")
    model = None
    if args.summary_model != "caller":
        model = MODEL if args.summary_model == "local" else Path(args.summary_model).expanduser()
        if model.suffix.lower() != ".gguf" or not model.is_file():
            ap.error(f"모델 파일(.gguf)이 없습니다: {model}")
        if not LLAMA.is_file():
            ap.error(f"llama-server가 없습니다: {LLAMA}")

    t0 = time.time()
    # All transcripts first, then the LLM: one 8GB card never has to hold both models.
    videos = [fetch(clean_url(u), out_root, args.whisper, args.auto) for u in args.urls]
    t1 = time.time()
    if model is None:
        for v in videos:
            print(v["work"] / "transcript.txt")
        log(f"[time] 스크립트 {t1 - t0:.0f}s (요약은 호출한 모델이 작성)")
        return
    with Llama(model, out_root / "llama-server.log") as llm:
        results = []
        for v in videos:
            body = summarize(llm, v)
            path = v["work"] / "summary.md"
            path.write_text(f"# {v['title']}\n\n- 채널: {v['channel']}\n- 길이: {v['length']}\n"
                            f"- 스크립트: {v['source']}\n- 요약 모델: {model.name}\n- 링크: {v['url']}\n\n{body}\n",
                            encoding="utf-8")
            results.append((v, body))
            print(path)
        if len(results) > 1:
            joined = "\n\n".join(f"### 영상: {v['title']}\n{b}" for v, b in results)
            if llm.tokens(joined) > MAX_INPUT:
                log("[llm] 종합 입력이 너무 길어 종합 요약을 건너뜁니다")
            else:
                path = out_root / f"combined-{time.strftime('%Y%m%d-%H%M%S')}.md"
                path.write_text(llm.ask("아래 영상별 요약을 비교해 공통 주제, 서로 다른 주장, "
                                        "종합 결론을 한국어 마크다운으로 정리하라.\n\n" + joined) + "\n",
                                encoding="utf-8")
                print(path)
    log(f"[time] 스크립트 {t1 - t0:.0f}s, 요약 {time.time() - t1:.0f}s")


if __name__ == "__main__":
    main()
