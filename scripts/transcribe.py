"""faster-whisper CLI wrapper (GPU/CPU).

Usage:
  python transcribe.py <audio-or-video> [--model large-v3-turbo] [--lang ko]
                       [--out outdir] [--device cuda] [--compute float16] [--gpu N]
Writes <name>.txt, <name>.srt, <name>.tsv next to the input (or --out dir).
With several GPUs it asks which one to use (exit code 3 if it cannot ask), unless
--gpu or CUDA_VISIBLE_DEVICES already says. --check-gpu only does that choice.
Messages are Korean on a Korean system and English otherwise (YT_SUMMARY_LANG=ko|en).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# Number GPUs the way nvidia-smi does.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

# ctranslate2 needs the cuBLAS/cuDNN DLLs from the nvidia-* wheels on PATH.
for _dll_dir in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("*/bin"):
    os.environ["PATH"] = str(_dll_dir) + os.pathsep + os.environ["PATH"]

ASK_GPU = 3  # exit code: several GPUs and nobody to ask


def system_language() -> str:
    """Return "ko" or "en" from YT_SUMMARY_LANG, else the OS display language."""
    forced = os.environ.get("YT_SUMMARY_LANG", "").lower()
    if forced in ("ko", "en"):
        return forced
    if os.name == "nt":
        import ctypes
        # The low 10 bits are the primary language ID; 0x12 is Korean.
        return "ko" if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x12 else "en"
    name = os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES") or os.environ.get("LANG") or ""
    return "ko" if name.lower().startswith("ko") else "en"


KOREAN = system_language() == "ko"


def say(ko: str, en: str) -> None:
    print(ko if KOREAN else en, file=sys.stderr, flush=True)


def list_gpus() -> list[tuple[str, str]]:
    """(index, description) for each NVIDIA GPU; empty if nvidia-smi cannot tell."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = [[cell.strip() for cell in line.split(",")] for line in r.stdout.splitlines()]
    return [(row[0], f"{row[1]} ({row[2]}, free {row[3]})") for row in rows if len(row) == 4]


def choose_gpu(wanted: str | None) -> str | None:
    """Return the GPU index to use, or None to leave the environment as it is."""
    if wanted is None and "CUDA_VISIBLE_DEVICES" in os.environ:
        return None
    gpus = list_gpus()
    indexes = [i for i, _ in gpus]
    if wanted is not None:
        if gpus and wanted not in indexes:
            say(f"GPU {wanted}번이 없습니다. 사용할 수 있는 번호: {', '.join(indexes)}",
                f"there is no GPU {wanted}; available: {', '.join(indexes)}")
            raise SystemExit(2)
        return wanted
    if len(gpus) < 2:
        return None
    for index, text in gpus:
        say(f"  GPU {index}: {text}", f"  GPU {index}: {text}")
    if sys.stdin and sys.stdin.isatty():
        say("GPU가 여러 개입니다. 사용할 번호를 입력하세요: ", "Several GPUs found. Enter the number to use: ")
        try:  # input()'s own prompt would go to stdout, which the caller may capture
            answer = input().strip()
        except EOFError:  # Windows reports the null device as a terminal
            answer = None
        if answer is not None:
            if answer not in indexes:
                say("잘못된 번호입니다", "not a valid number")
                raise SystemExit(2)
            return answer
    say("GPU가 여러 개입니다. --gpu 번호를 붙여 다시 실행하세요.",
        "Several GPUs found. Run again with --gpu N.")
    print(" ".join(indexes))
    raise SystemExit(ASK_GPU)


def fmt_ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?")
    ap.add_argument("--gpu", help="nvidia-smi의 GPU 번호" if KOREAN else "GPU index as shown by nvidia-smi")
    ap.add_argument("--check-gpu", action="store_true",
                    help="GPU만 고르고 번호를 출력" if KOREAN else "only choose the GPU and print its index")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--lang", default="auto", help="음성 언어: ko, en, ... 또는 auto" if KOREAN else "speech language: ko, en, ... or auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute", default="float16", help="float16 / int8_float16 / int8")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--vad", action="store_true", default=True)
    args = ap.parse_args()

    if args.check_gpu:
        print(choose_gpu(args.gpu) or "")
        return 0
    if not args.input:
        ap.error("입력 파일이 없습니다" if KOREAN else "no input file")
    src = Path(args.input)
    if not src.exists():
        say(f"파일이 없습니다: {src}", f"no such file: {src}")
        return 2
    outdir = Path(args.out) if args.out else src.parent
    outdir.mkdir(parents=True, exist_ok=True)
    stem = src.stem

    lang = None if args.lang == "auto" else args.lang
    if args.device == "cuda":
        gpu = choose_gpu(args.gpu)
        if gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    # Imported after the GPU choice, which CUDA reads once at start-up.
    from faster_whisper import WhisperModel

    t0 = time.time()
    try:
        model = WhisperModel(args.model, device=args.device, compute_type=args.compute)
    except Exception as e:  # GPU libs missing etc.
        say(f"[warn] {args.device}/{args.compute} 실패 ({e}). cpu/int8로 전환합니다",
            f"[warn] {args.device}/{args.compute} failed ({e}); falling back to cpu/int8")
        model = WhisperModel(args.model, device="cpu", compute_type="int8")
    say(f"[model] {args.model} 로딩 {time.time() - t0:.1f}s", f"[model] {args.model} loaded in {time.time() - t0:.1f}s")

    segments, info = model.transcribe(
        str(src),
        language=lang,
        beam_size=args.beam,
        vad_filter=args.vad,
        vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=False,
    )
    say(f"[info] 언어={info.language} 확률={info.language_probability:.2f} 길이={info.duration:.1f}s",
        f"[info] lang={info.language} p={info.language_probability:.2f} dur={info.duration:.1f}s")

    t1 = time.time()
    txt_lines, srt_lines, tsv_lines = [], [], ["start\tend\ttext"]
    for i, seg in enumerate(segments, 1):
        text = seg.text.strip()
        if not text:
            continue
        a, b = fmt_ts(seg.start), fmt_ts(seg.end)
        txt_lines.append(f"[{a[:8]}] {text}")
        srt_lines.append(f"{i}\n{a} --> {b}\n{text}\n")
        tsv_lines.append(f"{seg.start:.2f}\t{seg.end:.2f}\t{text}")
        if i % 50 == 0:
            say(f"[progress] {seg.end:.0f}s / {info.duration:.0f}s", f"[progress] {seg.end:.0f}s / {info.duration:.0f}s")

    (outdir / f"{stem}.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    (outdir / f"{stem}.srt").write_text("\n".join(srt_lines), encoding="utf-8")
    (outdir / f"{stem}.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    dt = time.time() - t1
    speed = info.duration / max(dt, 0.1)
    say(f"[done] {stem}: {len(txt_lines)}개 구간, {dt:.1f}s (실시간의 {speed:.1f}배)",
        f"[done] {stem}: {len(txt_lines)} segments in {dt:.1f}s ({speed:.1f}x realtime)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
