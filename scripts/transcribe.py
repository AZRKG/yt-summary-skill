"""faster-whisper CLI wrapper (GPU/CPU).

Usage:
  python transcribe.py <audio-or-video> [--model large-v3] [--lang ko]
                       [--out outdir] [--device cuda] [--compute float16]
Writes <name>.txt, <name>.srt, <name>.tsv next to the input (or --out dir).
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# Use the second card (RTX 5060 8GB); set CUDA_VISIBLE_DEVICES to override.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

# ctranslate2 needs the cuBLAS/cuDNN DLLs from the nvidia-* wheels on PATH.
for _dll_dir in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("*/bin"):
    os.environ["PATH"] = str(_dll_dir) + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel  # noqa: E402


def fmt_ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--lang", default="auto", help="ko, en, ... or auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute", default="float16", help="float16 / int8_float16 / int8")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--vad", action="store_true", default=True)
    args = ap.parse_args()

    src = Path(args.input)
    if not src.exists():
        print(f"no such file: {src}", file=sys.stderr)
        return 2
    outdir = Path(args.out) if args.out else src.parent
    outdir.mkdir(parents=True, exist_ok=True)
    stem = src.stem

    lang = None if args.lang == "auto" else args.lang
    t0 = time.time()
    try:
        model = WhisperModel(args.model, device=args.device, compute_type=args.compute)
    except Exception as e:  # GPU libs missing etc.
        print(f"[warn] {args.device}/{args.compute} failed ({e}); falling back to cpu/int8", file=sys.stderr)
        model = WhisperModel(args.model, device="cpu", compute_type="int8")
    print(f"[model] {args.model} loaded in {time.time() - t0:.1f}s", file=sys.stderr)

    segments, info = model.transcribe(
        str(src),
        language=lang,
        beam_size=args.beam,
        vad_filter=args.vad,
        vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=False,
    )
    print(
        f"[info] lang={info.language} p={info.language_probability:.2f} dur={info.duration:.1f}s",
        file=sys.stderr,
    )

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
            print(f"[progress] {seg.end:.0f}s / {info.duration:.0f}s", file=sys.stderr)

    (outdir / f"{stem}.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    (outdir / f"{stem}.srt").write_text("\n".join(srt_lines), encoding="utf-8")
    (outdir / f"{stem}.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    dt = time.time() - t1
    print(f"[done] {stem}: {len(txt_lines)} segments in {dt:.1f}s ({info.duration / max(dt, 0.1):.1f}x realtime)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
