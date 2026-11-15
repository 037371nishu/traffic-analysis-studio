"""
Batch processing for Traffic Analysis Studio.

Runs the same full analysis as the app's "Start Analysis" button
(core.notebook_backend.run_full_analysis) on every video in a folder,
one after another, and writes a combined summary at the end.

Used two ways:
  1. From the command line (project folder, .venv activated):
       python batch_process.py "C:\\path\\to\\videos"
       python batch_process.py "C:\\path\\to\\videos" --recursive
       python batch_process.py "C:\\path\\to\\videos" --skip-done
       python batch_process.py "C:\\path\\to\\videos" --test-seconds 30
       python batch_process.py "C:\\path\\to\\videos" --output "D:\\Results"
     If no folder is given, the project's "videos" folder is used.
  2. From the app: the "Batch Folder" button in ui_test.py calls run_batch().
"""
import argparse
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))          # so "core" is always found

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
DEFAULT_OUT = Path.home() / "Documents" / "Traffic Analysis Studio" / "outputs"


def find_videos(folder, recursive=False):
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in Path(folder).glob(pattern)
                  if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def duplicate_names(videos):
    """Results are stored per video name, so two videos with the same name would overwrite."""
    stems = {}
    for v in videos:
        stems.setdefault(v.stem, []).append(v)
    return {s: vs for s, vs in stems.items() if len(vs) > 1}


def fmt_secs(s):
    m, s = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02}m {s:02}s" if h else f"{m}m {s:02}s"


def load_saved_result(output_folder, source_video):
    """Rebuild an app-ready result from a video's saved output folder
    (used to view any video after a batch, including ones skipped as already done)."""
    import pandas as pd
    out, stem = Path(output_folder), Path(source_video).stem
    csv = out / f"{stem[:60]}_vehicles.csv"
    xlsx = out / f"{stem[:60]}_vehicles.xlsx"
    mp4 = out / f"{stem}_tracked.mp4"
    files = sorted(out.iterdir()) if out.is_dir() else []
    return {
        "counted": pd.read_csv(csv) if csv.is_file() else pd.DataFrame(),
        "excel": str(xlsx) if xlsx.is_file() else None,
        "graphs": [str(p) for p in files if p.suffix.lower() == ".png"],
        "annotated_video": str(mp4) if mp4.is_file() else None,
        "csv_files": [str(p) for p in files if p.suffix.lower() == ".csv"],
        "output_dir": str(out),
        "source_video": str(source_video),
    }


def run_batch(videos, out_root=DEFAULT_OUT, skip_done=False, test_seconds=None,
              on_video_start=None, on_progress=None, on_video_done=None, should_stop=None):
    """Analyse each video in turn. One failure does not stop the batch.

    Callbacks (all optional):
      on_video_start(index, total, video_path)
      on_progress(index, total, percent_of_this_video)
      on_video_done(index, total, summary_row)
      should_stop() -> True to stop before the next video
    Returns (summary_rows, summary_xlsx_path, last_successful_result).
    """
    import pandas as pd
    import core.notebook_backend as nb

    old_end = nb.END_S
    if test_seconds:
        nb.END_S = test_seconds
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    total = len(videos)
    summary, all_vehicles, last_result = [], [], None

    try:
        for i, video in enumerate(videos, 1):
            video = Path(video)
            if should_stop and should_stop():
                summary.append(dict(video=video.name, status="Cancelled (not started)"))
                continue
            if on_video_start:
                on_video_start(i, total, video)
            existing = out_root / video.stem / f"{video.stem[:60]}_vehicles.xlsx"
            if skip_done and existing.is_file():
                row = dict(video=video.name, status="Skipped (already done)",
                           output_folder=str(existing.parent), source_path=str(video))
                summary.append(row)
                if on_video_done:
                    on_video_done(i, total, row)
                continue

            start = time.time()
            try:
                result = nb.run_full_analysis(
                    str(video), output_root=str(out_root),
                    progress=(lambda pct, _i=i: on_progress(_i, total, pct)) if on_progress else None)
                df = result["counted"]
                speeds = df["speed_kmh"].dropna() if "speed_kmh" in df else []
                row = dict(
                    video=video.name,
                    status="Done",
                    vehicles_counted=len(df),
                    avg_speed_kmh_est=round(float(speeds.mean()), 1) if len(speeds) else None,
                    harsh_braking=int(df["accel_class"].isin(nb.ACCEL_CLASSES[:2]).sum())
                                  if "accel_class" in df else None,
                    right_turns=int((df["turn"] == "Right turn").sum()) if "turn" in df else None,
                    device=result.get("device"),
                    time_taken=fmt_secs(time.time() - start),
                    output_folder=result["output_dir"],
                    source_path=str(video),
                )
                all_vehicles.append(df.assign(video=video.name))
                last_result = dict(result, source_video=str(video))
            except Exception as exc:
                err_dir = out_root / video.stem
                err_dir.mkdir(parents=True, exist_ok=True)
                (err_dir / "ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
                row = dict(video=video.name, status=f"Failed: {exc}",
                           time_taken=fmt_secs(time.time() - start), output_folder=str(err_dir))
            summary.append(row)
            if on_video_done:
                on_video_done(i, total, row)
    finally:
        nb.END_S = old_end

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_xlsx = out_root / f"BATCH_SUMMARY_{stamp}.xlsx"
    with pd.ExcelWriter(summary_xlsx, engine="openpyxl") as xw:
        cols = ["video", "status", "vehicles_counted", "avg_speed_kmh_est", "harsh_braking",
                "right_turns", "time_taken", "device", "output_folder"]
        pd.DataFrame(summary).reindex(columns=cols).to_excel(xw, sheet_name="Summary", index=False)
        if all_vehicles:
            combined = pd.concat(all_vehicles, ignore_index=True)
            combined.to_excel(xw, sheet_name="All_Vehicles", index=False)
            pd.crosstab(combined.video, combined.vehicle_type, margins=True,
                        margins_name="TOTAL").to_excel(xw, sheet_name="Count_by_Video_Type")
    if all_vehicles:
        combined.to_csv(out_root / f"BATCH_all_vehicles_{stamp}.csv", index=False)
    return summary, str(summary_xlsx), last_result


def main():
    ap = argparse.ArgumentParser(description="Analyse every video in a folder.")
    ap.add_argument("folder", nargs="?", default=str(PROJECT_DIR / "videos"),
                    help="folder containing the videos (default: project 'videos' folder)")
    ap.add_argument("--output", default=str(DEFAULT_OUT), help=f"where results go (default: {DEFAULT_OUT})")
    ap.add_argument("--recursive", action="store_true", help="also look inside sub-folders")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip videos that already have a results Excel file")
    ap.add_argument("--test-seconds", type=float, default=None,
                    help="only analyse the first N seconds of each video (quick test)")
    args = ap.parse_args()

    folder = Path(args.folder).expanduser().resolve()
    out_root = Path(args.output).expanduser().resolve()
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")
    videos = find_videos(folder, args.recursive)
    if not videos:
        sys.exit(f"No videos ({', '.join(sorted(VIDEO_EXTS))}) found in {folder}")
    dupes = duplicate_names(videos)
    if dupes:
        print("These videos share a name, so their results would overwrite each other:")
        for vs in dupes.values():
            for v in vs:
                print(f"   {v}")
        sys.exit("Rename them first, then run again.")

    print(f"Found {len(videos)} video(s) in {folder}")
    print(f"Results folder: {out_root}")
    if args.test_seconds:
        print(f"TEST MODE: only the first {args.test_seconds:g} s of each video")
    print("Loading analysis backend...\n")

    t0 = time.time()

    def start(i, n, v):
        print(f"[{i}/{n}] {v.name}")

    def prog(i, n, pct):
        print(f"\r   progress: {int(pct):3d}%", end="", flush=True)

    def done(i, n, row):
        s = row["status"]
        if s == "Done":
            print(f"\r   done in {row['time_taken']}: {row['vehicles_counted']} vehicles counted")
        else:
            print(f"\r   {s}")

    summary, summary_xlsx, _ = run_batch(videos, out_root, args.skip_done, args.test_seconds,
                                         on_video_start=start, on_progress=prog, on_video_done=done)
    ok = sum(r["status"] == "Done" for r in summary)
    failed = sum(str(r["status"]).startswith("Failed") for r in summary)
    print("\n" + "=" * 60)
    print(f"Batch finished in {fmt_secs(time.time() - t0)}")
    print(f"  Done: {ok}   Failed: {failed}   Skipped: {len(summary) - ok - failed}")
    print(f"  Summary: {summary_xlsx}")
    if failed:
        print("  Failed videos have an ERROR.txt in their output folder.")
    print("=" * 60)


if __name__ == "__main__":
    main()
