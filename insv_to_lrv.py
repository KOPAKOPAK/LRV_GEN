"""
insv_to_lrv.py - batch converter: Insta360 X6 .insv -> .lrv proxy (with gyro data and the camera's file name).

Put this script into the folder with the .insv files and run it (double-click or `python insv_to_lrv.py`).
For every VID_<date>_<time>_00_<nnn>.insv it creates LRV_<date>_<time>_01_<nnn>.lrv in the same folder.

What it does for each file:
  1. ffmpeg scales both lens streams to the same square size, joins them side by side
     (output is 2*H x H pixels), encodes 8-bit HEVC without B-frames and copies the audio,
  2. the Insta360 'inst' box (gyro, exposure, preview) is copied from the .insv to the end of the new file,
  3. the file gets the final .lrv name (it is written under a temporary name first).

Needs ffmpeg and ffprobe: either next to this script or on the PATH.
"""
import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

# ----------------------------------------------------------------------------------------------
# SETTINGS - change these values (or override them from the command line, see --help)
# ----------------------------------------------------------------------------------------------
VERTICAL_RESOLUTION = 2048   # output height in pixels = size of one lens; output is 2x wider (1024 -> 2048x1024) _\\// KOPAKSON: 2048 works still great with my AMD 7800X3D, 32GB DDR5, RTX 5070
                             # the camera's own LRV uses 1024. Must be an even number.
BITRATE = None               # e.g. "8650k"; None = automatic (8650k at 1024, scaled up for larger sizes)
PRESET = "medium"            # x265 speed preset: ultrafast ... medium ... veryslow
SWAP_LENSES = False          # True = swap the left and right lens in the output
OVERWRITE = False            # True = replace existing .lrv files
RECURSIVE = False            # True = also process sub-folders
PARALLEL_FILES = 1           # how many files to convert at the same time
# ----------------------------------------------------------------------------------------------

NAME_RE = re.compile(r"^VID_(\d{8})_(\d{6})_00_(\d{3})\.insv$", re.I)

# (HEVC level, max luma samples per frame, max luma samples per second)
LEVELS = [
    ("4.0", 2228224, 66846720),
    ("4.1", 2228224, 133693440),
    ("5.0", 8912896, 267386880),
    ("5.1", 8912896, 534773760),
    ("5.2", 8912896, 1069547520),
]


def script_dir():
    return os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))


def find_tool(name):
    """Look for ffmpeg/ffprobe next to the script first, then on the PATH."""
    exe = name + (".exe" if os.name == "nt" else "")
    local = os.path.join(script_dir(), exe)
    if os.path.isfile(local):
        return local
    return shutil.which(name)


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def probe(ffprobe, path):
    r = run([ffprobe, "-v", "error", "-show_entries",
             "stream=index,codec_type,width,height,r_frame_rate,time_base:stream_tags=creation_time",
             "-of", "json", path])
    if r.returncode != 0:
        raise RuntimeError("ffprobe failed: " + r.stderr.strip()[-300:])
    return json.loads(r.stdout).get("streams", [])


def find_inst_box(path):
    """Return (offset, size) of the top-level 'inst' box, or None."""
    size = os.path.getsize(path)
    pos = 0
    with open(path, "rb") as f:
        while pos + 8 <= size:
            f.seek(pos)
            sz, typ = struct.unpack(">I4s", f.read(8))
            if sz == 1:                       # 64-bit size follows
                sz = struct.unpack(">Q", f.read(8))[0]
            elif sz == 0:                     # box runs to the end of the file
                sz = size - pos
            if sz < 8 or pos + sz > size:
                return None
            if typ == b"inst":
                return pos, sz
            pos += sz
    return None


def append_box(src, offset, size, dst):
    with open(src, "rb") as s, open(dst, "ab") as d:
        s.seek(offset)
        left = size
        while left:
            chunk = s.read(min(left, 8 << 20))
            if not chunk:
                raise IOError("unexpected end of the source file")
            d.write(chunk)
            left -= len(chunk)


def convert(a, src):
    date, tm, num = NAME_RE.match(os.path.basename(src)).groups()
    out = os.path.join(os.path.dirname(src), f"LRV_{date}_{tm}_01_{num}.lrv")
    tmp = out + ".tmp"

    if os.path.exists(out) and not a.force:
        return "skip", out, "already exists (use --force to replace)"

    streams = probe(a.ffprobe, src)
    vids = [s for s in streams if s.get("codec_type") == "video"]
    auds = [s for s in streams if s.get("codec_type") == "audio"]
    if len(vids) != 2:
        return "fail", out, f"expected 2 video streams, found {len(vids)}"

    box = find_inst_box(src)
    h = a.height
    fps = float(Fraction(vids[0]["r_frame_rate"]))
    pixels = 2 * h * h
    level = next((n for n, max_ps, max_sr in LEVELS if pixels <= max_ps and pixels * fps <= max_sr), "6.0")
    bitrate = a.bitrate or f"{int(8650 * (h / 1024) ** 1.5)}k"
    timescale = vids[0]["time_base"].split("/")[1]

    # In the X6 .insv, video stream 0 is the right lens and stream 1 the left lens.
    left, right = (0, 1) if a.swap else (1, 0)
    fc = (f"[0:v:{left}]scale={h}:{h}:flags=lanczos[l];"
          f"[0:v:{right}]scale={h}:{h}:flags=lanczos[r];"
          f"[l][r]hstack=inputs=2,format=yuv420p[v]")

    cmd = [a.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", src,
           "-filter_complex", fc, "-map", "[v]", "-map", "0:a:0?",
           "-fps_mode", "passthrough",
           "-c:v", "libx265", "-preset", a.preset, "-b:v", bitrate,
           "-x265-params", f"level-idc={level}:bframes=0:log-level=error",   # no B-frames: keeps PTS == DTS
           "-tag:v", "hvc1",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
           "-video_track_timescale", timescale,
           "-c:a", "copy", "-fflags", "+bitexact"]
    ct_v = vids[0].get("tags", {}).get("creation_time")
    if ct_v:
        cmd += ["-metadata:s:v:0", f"creation_time={ct_v}"]
    if auds:
        ct_a = auds[0].get("tags", {}).get("creation_time")
        if ct_a:
            cmd += ["-metadata:s:a:0", f"creation_time={ct_a}"]
    cmd += ["-f", "mp4", tmp]

    try:
        r = run(cmd)
        if r.returncode != 0:
            return "fail", out, "ffmpeg: " + r.stderr.strip()[-400:]
        note = ""
        if box:
            append_box(src, box[0], box[1], tmp)
        else:
            note = "WARNING: the .insv has no 'inst' box, the .lrv will have no gyro data"
        os.replace(tmp, out)
        st = os.stat(src)
        os.utime(out, (st.st_atime, st.st_mtime))
        return "ok", out, note
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def collect(folder, recursive):
    if recursive:
        found = [os.path.join(root, f) for root, _, files in os.walk(folder) for f in files if NAME_RE.match(f)]
    else:
        found = [os.path.join(folder, f) for f in os.listdir(folder) if NAME_RE.match(f)]
    return sorted(found)


def main():
    p = argparse.ArgumentParser(description="Batch convert Insta360 X6 .insv to .lrv (with gyro data).")
    p.add_argument("--folder", default=script_dir(), help="folder with the .insv files (default: the script's folder)")
    p.add_argument("--height", type=int, default=VERTICAL_RESOLUTION,
                   help=f"output vertical resolution = size of one lens in pixels (default {VERTICAL_RESOLUTION})")
    p.add_argument("--bitrate", default=BITRATE, help="video bitrate, e.g. 8650k (default: automatic)")
    p.add_argument("--preset", default=PRESET, help=f"x265 preset (default {PRESET})")
    p.add_argument("--swap", action="store_true", default=SWAP_LENSES, help="swap the left and right lens")
    p.add_argument("--force", action="store_true", default=OVERWRITE, help="replace existing .lrv files")
    p.add_argument("-r", "--recursive", action="store_true", default=RECURSIVE, help="include sub-folders")
    p.add_argument("--jobs", type=int, default=PARALLEL_FILES, help="files converted at the same time")
    p.add_argument("--no-pause", action="store_true", help="do not wait for Enter at the end")
    a = p.parse_args()

    # a double-click start has no command-line arguments: keep the window open at the end
    pause = len(sys.argv) == 1 and not a.no_pause and sys.stdin is not None and sys.stdin.isatty()
    code = run_all(a)
    if pause:
        input("\nPress Enter to close...")
    sys.exit(code)


def run_all(a):
    a.ffmpeg, a.ffprobe = find_tool("ffmpeg"), find_tool("ffprobe")
    if not a.ffmpeg or not a.ffprobe:
        print("ERROR: ffmpeg/ffprobe not found. Put ffmpeg.exe and ffprobe.exe next to this script or add them to PATH.")
        return 2
    if a.height < 64 or a.height % 2:
        print("ERROR: the vertical resolution must be an even number, at least 64.")
        return 2
    if not os.path.isdir(a.folder):
        print(f"ERROR: folder does not exist: {a.folder}")
        return 2

    files = collect(a.folder, a.recursive)
    print(f"Folder: {a.folder}")
    print(f"Found {len(files)} file(s) VID_*_00_*.insv, output {2 * a.height}x{a.height}")
    counts = {"ok": 0, "skip": 0, "fail": 0}

    def job(src):
        t0 = time.time()
        try:
            status, out, note = convert(a, src)
        except Exception as e:  # noqa: BLE001
            status, out, note = "fail", src, str(e)
        counts[status] += 1
        label = {"ok": "OK  ", "skip": "SKIP", "fail": "FAIL"}[status]
        print(f"[{label}] {os.path.basename(src)} -> {os.path.basename(out)} ({time.time() - t0:.0f} s) {note}",
              flush=True)

    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        list(ex.map(job, files))

    print(f"Done: {counts['ok']} created, {counts['skip']} skipped, {counts['fail']} failed")
    return 1 if counts["fail"] else 0


if __name__ == "__main__":
    main()
