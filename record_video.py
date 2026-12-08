"""Record a video of two methods, one above the other, from the SUMO window.

    python record_video.py
    python record_video.py --top none --bottom learned --trips 0 1 2
    python record_video.py --top distance --bottom learned --seed 4

The camera follows the ambulance closely, so the queue in front of it and the
signals are easy to see. Both runs use the same seed, which means the traffic
and the ambulance trips are identical. The output is a tall video (1080 wide)
that suits a LinkedIn post. An MP4 needs ffmpeg on the PATH; a GIF needs
nothing extra.
"""
import argparse
import os
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

from evc import scenario
from evc.controllers import run
from run_demo import make

TITLES = {"fixed": "Fixed-time signals, no priority", "none": "Adaptive signals, no priority",
          "distance": "Distance rule (standard preemption)", "queue": "Queue rule",
          "learned": "Learned priority policy"}
BG, INK, MUTED, RED, GREEN = (244, 244, 240), (40, 40, 40), (110, 110, 110), (200, 40, 40), (20, 130, 70)
W, H, HEAD = 1080, 600, 74
VIEW = "View #0"
FOLLOW = os.path.join(scenario.ROOT, "net", "view_follow.xml")


def font(size, bold=False):
    names = ("DejaVuSans-Bold.ttf", "arialbd.ttf") if bold else ("DejaVuSans.ttf", "arial.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def trip_times(method, args):
    """Run once without the window to learn when each ambulance departs and arrives."""
    res = run(make(method, args), seed=args.seed, vehicles_per_hour=args.demand, stop_at=args.limit)
    return res["trips"]


def record(method, args, folder, windows):
    """Run with the SUMO window, follow the chosen ambulances and save one frame per second."""
    state = {"tracking": None}
    wanted = {f"amb{k}" for k in args.trips}

    def on_step(sim):
        gui = sim.t.gui
        for vid in sim.active:
            if vid in wanted and state["tracking"] != vid and vid not in state:
                state[vid] = True
                state["tracking"] = vid
                gui.trackVehicle(VIEW, vid)
                gui.setZoom(VIEW, args.zoom)
                try:
                    sim.t.vehicle.highlight(vid, (255, 0, 0, 255), 9, -1, -1, 0)
                except Exception:
                    pass
        if state["tracking"] and state["tracking"] not in sim.active:     # it has arrived
            state["tracking"] = None
            gui.trackVehicle(VIEW, "")
            (x0, y0), (x1, y1) = sim.net.getBBoxXY()
            gui.setBoundary(VIEW, x0 - 30, y0 - 30, x1 + 30, y1 + 30)
        if any(a <= sim.time < b for a, b in windows):
            gui.screenshot(VIEW, os.path.join(folder, f"{method}_{sim.time:05d}.png"), W, H)

    last = max(b for _, b in windows) + 2
    run(make(method, args), seed=args.seed, vehicles_per_hour=args.demand, stop_at=last, gui=True,
        on_step=on_step, view_file=FOLLOW, window="1240,900", delay_ms=0)


def panel(method, folder, t, depart, arrival):
    shot = Image.open(os.path.join(folder, f"{method}_{t:05d}.png")).convert("RGB").resize((W, H))
    img = Image.new("RGB", (W, H + HEAD), BG)
    img.paste(shot, (0, HEAD))
    d = ImageDraw.Draw(img)
    d.text((18, 10), TITLES[method], fill=INK, font=font(26, bold=True))
    if t < depart:
        d.text((18, 44), "Ambulance about to enter", fill=MUTED, font=font(19))
    elif arrival is not None and t >= arrival:
        d.text((18, 44), f"Ambulance arrived in {arrival - depart:.0f} s", fill=GREEN, font=font(19, bold=True))
    else:
        d.text((18, 44), f"Ambulance on the road: {t - depart:.0f} s", fill=RED, font=font(19, bold=True))
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", default="none")
    ap.add_argument("--bottom", default="learned")
    ap.add_argument("--trips", type=int, nargs="+", default=[0, 1], help="which ambulance trips to show")
    ap.add_argument("--demand", type=int, default=7000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zoom", type=float, default=430, help="100 shows the whole city")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--limit", type=int, default=3600, help="last simulated second to consider")
    ap.add_argument("--distance", type=float, default=250.0)
    ap.add_argument("--margin", type=float, default=20.0)
    ap.add_argument("--model", type=str, default="models/priority_policy.npz")
    ap.add_argument("--out", type=str, default="media/ambulance_top_bottom")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    folder = tempfile.mkdtemp(prefix="evc_frames_")
    methods = (args.top, args.bottom)

    times = {m: trip_times(m, args) for m in methods}
    windows, clips = [], []
    for k in args.trips:
        vid = f"amb{k}"
        if any(vid not in times[m] or times[m][vid][1] is None for m in methods):
            print(f"trip {k} did not finish under both methods, skipped")
            continue
        depart = times[methods[0]][vid][0]
        end = max(times[m][vid][1] for m in methods) + 5
        windows.append((depart - 2, end))
        clips.append((vid, depart - 2, end))
        print(f"trip {k}: " + ", ".join(f"{TITLES[m]} {times[m][vid][1] - times[m][vid][0]:.0f} s" for m in methods))
    if not windows:
        raise SystemExit("nothing to record")

    for m in methods:
        record(m, args, folder, windows)

    frames = []
    for vid, start, end in clips:
        for t in range(int(start) + 1, int(end)):
            try:
                parts = [panel(m, folder, t, times[m][vid][0], times[m][vid][1]) for m in methods]
            except FileNotFoundError:
                continue
            both = Image.new("RGB", (W, 2 * (H + HEAD) + 10), INK)
            both.paste(parts[0], (0, 0))
            both.paste(parts[1], (0, H + HEAD + 10))
            frames.append(both)
    if not frames:
        raise SystemExit("no frames were recorded")

    if shutil.which("ffmpeg"):
        w, h = frames[0].size
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", str(args.fps), "-i", "-", "-vf", f"crop={w - w % 2}:{h - h % 2}:0:0",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", args.out + ".mp4"]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        p.wait()
        print(f"saved {args.out}.mp4 ({len(frames)} frames, {w}x{h})")
    else:
        print("ffmpeg was not found, so only the GIF is saved")
    small = [f.resize((f.width // 2, f.height // 2), Image.LANCZOS) for f in frames[::3]]
    base = small[0].quantize(colors=48)
    pal = [f.quantize(palette=base, dither=Image.Dither.NONE) for f in small]
    pal[0].save(args.out + ".gif", save_all=True, append_images=pal[1:], duration=int(3000 / args.fps),
                loop=0, optimize=True)
    print(f"saved {args.out}.gif")
    shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
