"""Adapted from the user's Crash_Analysis_commented_batch (1).ipynb, cells S1 and B2.
Preserves original model, tracker, movement, speed and graph calculations. Review accuracy before operational use.
"""
import os, sys, glob, math, pickle, time, json
from collections import defaultdict, Counter
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
import imageio_ffmpeg
from sklearn.cluster import KMeans
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage
from ultralytics import YOLO
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
BUNDLE_DIR = Path(getattr(sys, '_MEIPASS', PROJECT_DIR))
BASE = str(PROJECT_DIR)
VIDEO_DIR = str(PROJECT_DIR / 'videos')
OUT = str(Path.home() / 'Documents' / 'Traffic Analysis Studio' / 'outputs')
TYPE_MODEL = str(BUNDLE_DIR / 'models' / 'vehicle_types_team_v3.pt')
DETECT_MODEL = str(BUNDLE_DIR / 'models' / 'yolov8s.pt')
VIDEO = ''
STEM = ''

# ============================================================================================
# CELL 1b: PROCESSING SETTINGS
# PURPOSE : every tunable number in one place: time range, frame step, image size, confidence, fragment/parked
#           filters, type-matching thresholds, lanes (polygons or auto routes); writes the tracker config.
# RUN     : after Cell 1, and after changing any setting.
# OUTPUT  : bytetrack_custom.yaml in Results/
# ============================================================================================
# PROCESSING
START_S, END_S = 0, None   # Test first with END_S = 60, then None = whole video
FRAME_STEP = 1             # 2 = every 2nd frame 
IMGSZ      =  960          # 1920x1080 video: 960 balances far cars vs speed (1280 = better, slower)
CONF_MIN   = 0.25
MIN_FRAMES = 15            # tracks shorter than this (processed frames) are fragments -> dropped
MIN_MOVE_FRAC = 0.5        # must move >= half its own width, else parked/static
SMOOTH_WIN = 7
MAX_ASPECT = 1.6           # box taller than 1.6 x width = pole / sign -> ignored

# VEHICLE TYPE (trained model)
TYPE_CONF, TYPE_IOU, TYPE_EVERY, TYPE_MIN_HITS = 0.25, 0.40, 3, 3
EXCLUDE = {"Road Signs", "Sign board", "Traffic light"}         
COCO_VEHICLES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

# LANES: fill after looking at the grid in Cell 2 (corner points, any order around the shape) ----
LANE_POLYGONS = {}
# LANE_POLYGONS = {"NB Lane 1": [(820,1080),(900,600),(960,600),(1000,1080)],
#                  "NB Lane 2": [(1000,1080),(960,600),(1020,600),(1180,1080)]}
AUTO_ROUTES = 6            # used only when LANE_POLYGONS is empty

TRACKER = os.path.join(OUT, 'bytetrack_custom.yaml')

# ============================================================================================
# SPEED S1: SPEED + ACCELERATION SETTINGS AND FUNCTIONS (no calibration)
# PURPOSE : km/h without camera calibration: each vehicle is its own ruler (body lengths per second x typical
#           length of its type), corrected for diagonal and toward/away movement; ID-switch jumps and edge frames
#           removed. Speed classes: queued <5, low 5-15, moving >=15, unreliable, no speed (no speed limit used).
#           Acceleration / deceleration: the same ruler frame by frame, smoothed over 1 s, gives m/s^2 along each
#           vehicle's path -> peak acceleration, peak braking, harsh-braking / harsh-acceleration flags + charts.
#           Also needed by the batch (B2-B4).
# RUN     : after Cell 6 (single video) or before B1 (batch).
# INPUT   : -
# OUTPUT  : functions add_speed_kmh(), speed_tables(), accel_tables(), accel_charts(), spot_check();
#           SPEED_CLASSES, ACCEL_CLASSES
# ============================================================================================
LOW_SPEED_KMH     = 15      # below this while moving = "Low speed"
CRAWL_KMH         = 5       # below this = "Queued / creeping"
MAX_PLAUSIBLE_KMH = 110     # above this = tracking error, not a real speed
MIN_IN_GROUP      = 5       # relative speed needs >= 5 vehicles in a route+direction group

VEHICLE_LENGTH_M = {"car-sedan": 4.7, "car-hatchback": 4.2, "car-SUV": 4.8, "car-UTE": 5.3, "car-wagon": 4.8,
                    "Van": 5.2, "Car (untyped)": 4.6, "Car": 4.6, "Motorcycle": 2.2, "Bus": 12.5, "Truck": 10.0}
DEFAULT_LENGTH_M = 4.6
SIZE_FACTOR      = 1.0      # overall scale; tune ONCE with the spot check (S4), then keep for all videos
WL_RATIO         = 0.4      # car width / length: removes the extra box size when a car moves diagonally
VERTICAL_FACTOR  = 1.25     # box height includes the car's roof, so a car moving toward/away looks longer
ROUGH_TYPES      = {"Truck", "Bus"}   # real length varies a lot (6-25 m) -> speed flagged as rough
EDGE_PX          = 5        # ignore frames where the box touches the image edge (vehicle cut off)

# ACCELERATION / DECELERATION
ACCEL_WIN_S   = 1.0         # speed smoothed over 1 s; acceleration = change of that speed over 1 s
HARSH_DECEL   = -3.0        # m/s^2: braking at least this hard = "harsh braking" (~0.3 g)
HARSH_ACCEL   = 2.5         # m/s^2: accelerating at least this hard = "harsh acceleration"
HARSH_MIN_S   = 0.3         # must last at least 0.3 s (one noisy frame is not an event)
MAX_PLAUSIBLE_ACCEL = 8.0   # |a| above this = box noise, ignored (a car cannot brake much harder than ~0.8 g)

SPEED_CLASSES = [f"Queued / creeping (<{CRAWL_KMH} km/h)", f"Low speed ({CRAWL_KMH}-{LOW_SPEED_KMH} km/h)",
                 f"Moving (>={LOW_SPEED_KMH} km/h)", "Unreliable (tracking error)", "No speed (not enough clean frames)"]
CLS_COL = dict(zip(SPEED_CLASSES, ["#6a1b9a", "#1565c0", "#2e7d32", "#000000", "#9e9e9e"]))
ACCEL_CLASSES = ["Harsh braking + harsh acceleration", "Harsh braking", "Harsh acceleration", "Smooth",
                 "No data (speed unreliable / too short)"]

def _cruise(v, win):
    v = v.replace([np.inf, -np.inf], np.nan).rolling(win, center=True, min_periods=1).median()
    top = v.quantile(0.95)
    if not np.isfinite(top) or top <= 0:
        return np.nan
    mv = v[v > 0.15 * top]
    return float(mv.median()) if len(mv) >= 3 else np.nan

def add_speed_kmh(counted, traj, fps, step, frame_w, frame_h, return_profile=False):  ### Used for Acceleration charts
    win = max(3, int(0.5 * fps / step) | 1); k = max(1, win // 2)
    t = traj.sort_values(["track_id", "frame"]).copy()
    g = t.groupby("track_id")
    step_px = np.hypot(g.sx.diff(), g.sy.diff())
    bw, bh = (t.x2 - t.x1).clip(lower=1), (t.y2 - t.y1).clip(lower=1)
    jump = step_px > 0.4 * bw * step                                  # ID switch / box jump
    edge = (t.x1 < EDGE_PX) | (t.y1 < EDGE_PX) | (t.x2 > frame_w - EDGE_PX) | (t.y2 > frame_h - EDGE_PX)
    dx = (g.sx.shift(-k) - g.sx.shift(k)).fillna(g.sx.diff()); dy = (g.sy.shift(-k) - g.sy.shift(k)).fillna(g.sy.diff())
    n = np.hypot(dx, dy).replace(0, np.nan)
    cos_, sin_ = (dx / n).abs(), (dy / n).abs()
    extent = bw * cos_ + bh * sin_                                     # box size along the direction of travel
    length_px = extent / (1 + WL_RATIO * 2 * sin_ * cos_)              # remove width that shows when diagonal
    vert = 1 + (VERTICAL_FACTOR - 1) * sin_                            # remove roof/height for up/down travel
    ok_frame = ~jump & ~edge
    t["bl_s"] = (step_px / g.time_s.diff() / length_px * vert).where(ok_frame)   # body lengths per second
    c = counted.copy()
    c["id_switch_frames"] = c.track_id.map(jump.groupby(t.track_id).sum()).fillna(0).astype(int)
    c["body_lengths_per_s"] = c.track_id.map(t.groupby("track_id").bl_s.apply(lambda s: _cruise(s, win))).round(2)
    c["assumed_length_m"] = c.vehicle_type.map(VEHICLE_LENGTH_M).fillna(DEFAULT_LENGTH_M)
    c["speed_kmh"] = (c.body_lengths_per_s * c.assumed_length_m * SIZE_FACTOR * 3.6).round(1)
    c["speed_method"] = np.where(c.vehicle_type.isin(ROUGH_TYPES), "size-scaled (rough: length varies)", "size-scaled")
    # relative speed vs vehicles on the same route + direction (km/h)
    grp = [c.lane, c.direction]
    med = c.groupby(grp).speed_kmh.transform("median")
    c["rel_speed_pct"] = (100 * c.speed_kmh / med).where(c.groupby(grp).track_id.transform("count") >= MIN_IN_GROUP).round(0)
    s = c.speed_kmh
    bad = (s > MAX_PLAUSIBLE_KMH) | (c.id_switch_frames > 0.05 * c.frames)
    c["speed_class"] = np.select([s.isna(), bad, s < CRAWL_KMH, s < LOW_SPEED_KMH],
                                 [SPEED_CLASSES[4], SPEED_CLASSES[3], SPEED_CLASSES[0], SPEED_CLASSES[1]],
                                 SPEED_CLASSES[2])
    c.loc[bad, "speed_kmh"] = np.nan                                 

    # ACCELERATION / DECELERATION 
    aw = max(3, int(ACCEL_WIN_S * fps / step) | 1); h = aw // 2     
    t["len_px"] = length_px.where(ok_frame)
    t["len_px"] = t.groupby("track_id").len_px.transform(lambda s: s.rolling(aw, center=True, min_periods=1).median()
                                                                  .ffill().bfill())     
    t["vert"] = vert; t["vert"] = t.groupby("track_id").vert.transform(lambda s: s.ffill().bfill()).fillna(1)
    L_m = t.track_id.map(c.set_index("track_id").assumed_length_m) * SIZE_FACTOR
    v = (step_px / t.groupby("track_id").time_s.diff() / t.len_px * t.vert * L_m).where(ok_frame)   # m/s per frame
    t["v_ms"] = v
    g = t.groupby("track_id")
    t["v_ms"] = g.v_ms.transform(lambda s: s.rolling(aw, center=True, min_periods=max(2, h)).median()
                                             .rolling(aw, center=True, min_periods=max(2, h)).mean())
    g = t.groupby("track_id")
    a = (g.v_ms.shift(-h) - g.v_ms.shift(h)) / (g.time_s.shift(-h) - g.time_s.shift(h))
    t["accel_ms2"] = a.where(a.abs() <= MAX_PLAUSIBLE_ACCEL)
    good_ids = set(c.track_id[c.speed_kmh.notna()])
    t.loc[~t.track_id.isin(good_ids), ["v_ms", "accel_ms2"]] = np.nan  
    t["speed_kmh_f"] = (t.v_ms * 3.6).round(1)
    t["accel_ms2"] = t.accel_ms2.round(2)
    min_frames = max(1, int(round(HARSH_MIN_S * fps / step)))
    rows = []
    for tid, q in t.groupby("track_id"):
        aq = q.accel_ms2
        if aq.notna().sum() < aw:
            rows.append(dict(track_id=tid)); continue
        i_min, i_max = aq.idxmin(), aq.idxmax()
        rows.append(dict(track_id=tid, max_accel_ms2=round(aq.max(), 2), max_decel_ms2=round(aq.min(), 2),
                         mean_abs_accel_ms2=round(aq.abs().mean(), 2),
                         harsh_braking_s=round((aq <= HARSH_DECEL).sum() * step / fps, 2),
                         harsh_accel_s=round((aq >= HARSH_ACCEL).sum() * step / fps, 2),
                         max_decel_time_s=round(q.time_s[i_min], 2), max_decel_x=round(q.sx[i_min]), max_decel_y=round(q.sy[i_min]),
                         max_accel_time_s=round(q.time_s[i_max], 2),
                         min_speed_kmh=round(q.speed_kmh_f.min(), 1), max_speed_kmh=round(q.speed_kmh_f.max(), 1)))
    acc = pd.DataFrame(rows)
    c = c.drop(columns=[x for x in acc.columns if x != "track_id" and x in c]).merge(acc, on="track_id", how="left")
    hb = c.harsh_braking_s >= min_frames * step / fps - 1e-9
    ha = c.harsh_accel_s >= min_frames * step / fps - 1e-9
    c["accel_class"] = np.select([c.max_decel_ms2.isna(), hb & ha, hb, ha],
                                 [ACCEL_CLASSES[4], ACCEL_CLASSES[0], ACCEL_CLASSES[1], ACCEL_CLASSES[2]], ACCEL_CLASSES[3])
    if return_profile:
        prof = t[["track_id", "frame", "time_s", "sx", "sy", "speed_kmh_f", "accel_ms2"]].merge(
            c[["track_id", "vehicle_type", "lane", "direction"]], on="track_id")
        return c, prof
    return c

def speed_tables(c):
    cols = [k for k in SPEED_CLASSES if k in set(c.speed_class)] + ["TOTAL"]
    by_type = pd.crosstab(c.vehicle_type, c.speed_class, margins=True, margins_name="TOTAL").reindex(columns=cols).fillna(0).astype(int)
    by_lane = pd.crosstab([c.lane, c.direction], c.speed_class, margins=True, margins_name="TOTAL").reindex(columns=cols).fillna(0).astype(int)
    ok = c[c.speed_kmh.notna()]
    stats = (ok.groupby("vehicle_type")
               .agg(vehicles=("track_id", "count"), mean_kmh=("speed_kmh", "mean"), median_kmh=("speed_kmh", "median"),
                    p85_kmh=("speed_kmh", lambda x: x.quantile(0.85)), max_kmh=("speed_kmh", "max"),
                    low_or_creeping=("speed_class", lambda x: x.isin(SPEED_CLASSES[:2]).sum()))
               .round(1))
    stats["pct_low_or_creeping"] = (100 * stats.low_or_creeping / stats.vehicles).round(1)
    per_vehicle = c[["track_id", "vehicle_type", "lane", "direction", "entry_time_s", "speed_kmh", "speed_class",
                     "rel_speed_pct", "max_accel_ms2", "max_decel_ms2", "accel_class", "body_lengths_per_s",
                     "assumed_length_m", "id_switch_frames", "speed_method"]].sort_values("speed_kmh", ascending=False)
    return by_type, by_lane, stats, per_vehicle

def accel_tables(c):
    cols = [k for k in ACCEL_CLASSES if k in set(c.accel_class)] + ["TOTAL"]
    by_type = pd.crosstab(c.vehicle_type, c.accel_class, margins=True, margins_name="TOTAL").reindex(columns=cols).fillna(0).astype(int)
    by_lane = pd.crosstab([c.lane, c.direction], c.accel_class, margins=True, margins_name="TOTAL").reindex(columns=cols).fillna(0).astype(int)
    ok = c[c.max_decel_ms2.notna()]
    stats = (ok.groupby("vehicle_type")
               .agg(vehicles=("track_id", "count"),
                    median_peak_accel_ms2=("max_accel_ms2", "median"), max_accel_ms2=("max_accel_ms2", "max"),
                    median_peak_decel_ms2=("max_decel_ms2", "median"), max_decel_ms2=("max_decel_ms2", "min"),
                    harsh_braking=("accel_class", lambda x: x.isin(ACCEL_CLASSES[:2]).sum()),
                    harsh_accel=("accel_class", lambda x: x.isin([ACCEL_CLASSES[0], ACCEL_CLASSES[2]]).sum()))
               .round(2))
    stats["pct_harsh_braking"] = (100 * stats.harsh_braking / stats.vehicles).round(1)
    per_vehicle = c[["track_id", "vehicle_type", "lane", "direction", "entry_time_s", "speed_kmh", "min_speed_kmh",
                     "max_speed_kmh", "max_accel_ms2", "max_decel_ms2", "harsh_braking_s", "harsh_accel_s",
                     "max_decel_time_s", "max_decel_x", "max_decel_y", "accel_class"]].sort_values("max_decel_ms2")
    return by_type, by_lane, stats, per_vehicle

def accel_charts(prof, c, bg, title, prefix):
    files = []
    p = prof.dropna(subset=["accel_ms2"]); ok = c[c.max_decel_ms2.notna()]
    if p.empty or ok.empty:
        return files
    # (1) distribution + by type + by route
    fig, ax = plt.subplots(1, 3, figsize=(20, 5.5))
    lim = MAX_PLAUSIBLE_ACCEL
    ax[0].hist(p.accel_ms2.clip(-lim, lim), bins=np.arange(-lim, lim + 0.25, 0.25), color="#5f6b7a")
    ax[0].axvspan(-lim, HARSH_DECEL, color="#c62828", alpha=0.12, label=f"harsh braking (<= {HARSH_DECEL} m/s²)")
    ax[0].axvspan(HARSH_ACCEL, lim, color="#2e7d32", alpha=0.12, label=f"harsh acceleration (>= {HARSH_ACCEL} m/s²)")
    ax[0].axvline(0, color="k", lw=0.8); ax[0].set_yscale("log")
    ax[0].set_xlabel("acceleration (m/s²)   <- braking | accelerating ->"); ax[0].set_ylabel("frames (log scale)")
    ax[0].set_title("Acceleration of every vehicle, every frame"); ax[0].legend(fontsize=8, loc="upper left")
    st = ok.groupby("vehicle_type").agg(acc=("max_accel_ms2", "median"), dec=("max_decel_ms2", "median"),
                                        n=("track_id", "count")).sort_values("dec")
    y = np.arange(len(st))
    ax[1].barh(y, st.acc, color="#2e7d32", label="median peak acceleration")
    ax[1].barh(y, st.dec, color="#c62828", label="median peak braking")
    ax[1].axvline(HARSH_DECEL, color="#c62828", ls="--", lw=1); ax[1].axvline(HARSH_ACCEL, color="#2e7d32", ls="--", lw=1)
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_yticks(y); ax[1].set_yticklabels([f"{i} ({n})" for i, n in zip(st.index, st.n)])
    ax[1].set_xlabel("m/s²"); ax[1].set_title("Peak acceleration / braking per vehicle type"); ax[1].legend(fontsize=8)
    ev = ok.assign(brake=ok.accel_class.isin(ACCEL_CLASSES[:2]),
                   accel=ok.accel_class.isin([ACCEL_CLASSES[0], ACCEL_CLASSES[2]])).groupby("lane")[["brake", "accel"]].sum()
    y = np.arange(len(ev))
    ax[2].barh(y - 0.2, ev.brake, height=0.4, color="#c62828", label="harsh braking")
    ax[2].barh(y + 0.2, ev.accel, height=0.4, color="#2e7d32", label="harsh acceleration")
    ax[2].set_yticks(y); ax[2].set_yticklabels(ev.index); ax[2].set_xlabel("vehicles")
    ax[2].set_title("Harsh events by approach / route"); ax[2].legend(fontsize=8)
    fig.suptitle(f"{title}: acceleration and deceleration ({len(ok)} vehicles with reliable speed)")
    f1 = f"{prefix}_accel_decel.png"; fig.savefig(f1, dpi=70, bbox_inches="tight"); plt.close(fig); files.append(f1)
    # (2) map of harsh braking / acceleration on the first frame
    fig = plt.figure(figsize=(16, 9)); plt.imshow(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    for tid, q in p.groupby("track_id"):
        plt.plot(q.sx, q.sy, color="white", lw=0.6, alpha=0.35)
    hb_ids = set(c.track_id[c.accel_class.isin(ACCEL_CLASSES[:2])])                    # same vehicles as the tables
    ha_ids = set(c.track_id[c.accel_class.isin([ACCEL_CLASSES[0], ACCEL_CLASSES[2]])])
    hb = p[(p.accel_ms2 <= HARSH_DECEL) & p.track_id.isin(hb_ids)]
    ha = p[(p.accel_ms2 >= HARSH_ACCEL) & p.track_id.isin(ha_ids)]
    plt.scatter(hb.sx, hb.sy, s=10, color="#ff1744", label=f"harsh braking ({hb.track_id.nunique()} vehicles)")
    plt.scatter(ha.sx, ha.sy, s=10, color="#00e676", label=f"harsh acceleration ({ha.track_id.nunique()} vehicles)")
    plt.legend(loc="upper right"); plt.axis("off"); plt.title(f"{title}: where vehicles brake / accelerate hard")
    f2 = f"{prefix}_accel_map.png"; fig.savefig(f2, dpi=70, bbox_inches="tight"); plt.close(fig); files.append(f2)
    # (3) speed + acceleration profile of the 6 hardest-braking vehicles
    top = ok.nsmallest(6, "max_decel_ms2")
    fig, axs = plt.subplots(2, 3, figsize=(18, 8)); axs = axs.ravel()
    for a_, r in zip(axs, top.itertuples()):
        q = prof[prof.track_id == r.track_id]; tt = q.time_s - q.time_s.iloc[0]
        a_.plot(tt, q.speed_kmh_f, color="#1565c0", lw=2); a_.set_ylabel("speed (km/h)", color="#1565c0")
        a_.set_ylim(0, max(10, q.speed_kmh_f.max() * 1.1))
        a2 = a_.twinx(); a2.plot(tt, q.accel_ms2, color="#c62828", lw=1.2)
        a2.axhline(0, color="grey", lw=0.6); a2.axhline(HARSH_DECEL, color="#c62828", ls="--", lw=0.8)
        a2.set_ylabel("acceleration (m/s²)", color="#c62828")
        a_.set_title(f"ID {r.track_id} {r.vehicle_type}, {r.lane} @ {r.entry_time_s:.0f}s\npeak braking {r.max_decel_ms2} m/s²",
                     fontsize=9)
        a_.set_xlabel("seconds since entering view")
    for a_ in axs[len(top):]:
        a_.axis("off")
    fig.suptitle(f"{title}: speed (blue) and acceleration (red) of the hardest-braking vehicles"); fig.tight_layout()
    f3 = f"{prefix}_speed_profiles.png"; fig.savefig(f3, dpi=70, bbox_inches="tight"); plt.close(fig); files.append(f3)
    return files

def spot_check(c):
    ok = c[c.speed_kmh.notna() & c.speed_class.isin(SPEED_CLASSES[1:3])]
    if ok.empty:
        return pd.DataFrame()
    n = ok.groupby(["lane", "direction"]).track_id.transform("count")
    ok = ok[n >= 5]
    if ok.empty:
        return pd.DataFrame()
    s = ok.loc[ok.groupby(["lane", "direction"]).frames.idxmax()].copy()
    s["watch_at"] = s.entry_time_s.apply(lambda x: f"{int(x // 60)}:{x % 60:04.1f}")
    s["sec_per_car_length"] = (1 / s.body_lengths_per_s).round(2)
    return s[["track_id", "vehicle_type", "lane", "direction", "watch_at", "speed_kmh", "sec_per_car_length"]]
print("Speed + Acceleration Functions set")

PROGRESS_CALLBACK = None
DEVICE = "cpu"
REDO = True
MAKE_VIDEO = True
AUTO_IMGSZ = True
LANES_BY_VIDEO = {}
ROUTES_BY_VIDEO = {}
START_S, END_S = 0, None
STITCH_GAP_S, STITCH_DIST_PX = 1.5, 120
TOP_BY_VIDEO = {}

# =====================================================================================
# B2: BATCH FUNCTIONS (same logic as Cells 3, 4, 6, 7, 8 + speed, one video at a time)
# PURPOSE : defines the pipeline for ONE video as functions so B3 can loop over all videos.
#           Names start with b_ so they never overwrite the single-video functions.
#   track_video     -> Cell 3 : detect + track + type votes (cached to *_raw_tracks.csv / *_votes.pkl)
#   clean_and_count -> Cell 4 + 6 : drop fragments/parked, smooth, join split IDs, type, direction, lane
#   b_auto_arms     -> finds the intersection arms + each vehicle's turn automatically (no zones to draw)
#   add_speed_kmh   -> S1 : km/h from vehicle size, speed class, acceleration / braking per vehicle
#   right_turns     -> right-turn counts (by approach arm x type) + list of every right-turning vehicle
#   outputs         -> Cell 7 + 8 + S3 : annotated video, trajectory, speed + acceleration charts, Excel per video
#   process_one     -> runs all of the above for one video
# RUN     : once after B1 (it only defines functions, nothing is processed yet).
# =====================================================================================
def b_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-6)

def track_video(video, stem, imgsz):
    raw_csv, vpk = os.path.join(OUT, f"{stem}_raw_tracks.csv"), os.path.join(OUT, f"{stem}_votes.pkl")
    if os.path.exists(raw_csv) and os.path.exists(vpk) and not REDO:
        print("  tracks cached"); return pd.read_csv(raw_csv), pickle.load(open(vpk, "rb"))
    det, typ = YOLO(DETECT_MODEL), YOLO(TYPE_MODEL)          # fresh models = fresh track IDs per video
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25; n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(START_S * fps); f1 = min(n, int(END_S * fps)) if END_S else n
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    rows, dv, tv, th = [], defaultdict(Counter), defaultdict(Counter), Counter()
    k, t0 = 0, time.time()
    for f in range(f0, f1):
        if (f - f0) % FRAME_STEP:
            cap.grab(); continue
        ok, fr = cap.read()
        if not ok:
            break
        r = det.track(fr, persist=True, tracker=TRACKER, conf=CONF_MIN,
                      classes=list(COCO_VEHICLES), imgsz=imgsz, verbose=False, device=DEVICE)[0]
        tb = []
        if k % TYPE_EVERY == 0:
            t = typ(fr, conf=TYPE_CONF, imgsz=imgsz, verbose=False, device=DEVICE)[0]
            tb = [(b, typ.names[int(c)], cf) for b, c, cf in
                  zip(t.boxes.xyxy.tolist(), t.boxes.cls.tolist(), t.boxes.conf.tolist())
                  if typ.names[int(c)] not in EXCLUDE]
        if r.boxes.id is not None:
            for tid, c, cf, b in zip(r.boxes.id.int().tolist(), r.boxes.cls.int().tolist(),
                                     r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                x1, y1, x2, y2 = b
                if (y2 - y1) > MAX_ASPECT * (x2 - x1):
                    continue
                area = (x2 - x1) * (y2 - y1)
                dv[tid][COCO_VEHICLES[c]] += cf * area
                if tb:
                    ious = [b_iou(b, q[0]) for q in tb]; j = int(np.argmax(ious))
                    if ious[j] >= TYPE_IOU:
                        tv[tid][tb[j][1]] += tb[j][2] * area; th[tid] += 1
                rows.append((f, f / fps, tid, cf, x1, y1, x2, y2))
        k += 1
        if PROGRESS_CALLBACK is not None and k % 5 == 0:
            PROGRESS_CALLBACK(min(75, int(k * 75 / max(1, (f1-f0)//max(1,FRAME_STEP)))))
        if k % 500 == 0:
            el = time.time() - t0
            print(f"  {f - f0}/{f1 - f0} frames, ~{el / (f - f0 + 1) * (f1 - f) / 60:.0f} min left", flush=True)
    cap.release()
    raw = pd.DataFrame(rows, columns=["frame", "time_s", "track_id", "conf", "x1", "y1", "x2", "y2"])
    V = dict(dvote=dict(dv), tvote=dict(tv), thits=dict(th), FPS=fps, N=n, F0=f0, F1=f1, FRAME_STEP=FRAME_STEP)
    raw.to_csv(raw_csv, index=False); pickle.dump(V, open(vpk, "wb"))
    return raw, V

def b_type_of(ids, V):
    tv, dv, hits = Counter(), Counter(), 0
    for i in ids:
        tv.update(V["tvote"].get(i, {})); dv.update(V["dvote"].get(i, {})); hits += V["thits"].get(i, 0)
    if tv and hits >= TYPE_MIN_HITS:
        w, s = tv.most_common(1)[0]; return w, "trained", round(s / sum(tv.values()), 2)
    w, s = dv.most_common(1)[0]
    return ("Car (untyped)" if w == "Car" else w), "detector", round(s / sum(dv.values()), 2)

def b_direction(dx, dy, still_px):
    if math.hypot(dx, dy) < still_px:
        return "Stationary"
    a = (math.degrees(math.atan2(-dy, dx)) + 360) % 360
    return ["East (right)", "North-East", "North (up/away)", "North-West", "West (left)",
            "South-West", "South (down/toward)", "South-East"][int((a + 22.5) // 45) % 8]

def b_smooth(d):
    d = d.sort_values(["track_id", "frame"]).copy()
    g = d.groupby("track_id")
    d["sx"] = g.gx.transform(lambda s: s.rolling(SMOOTH_WIN, center=True, min_periods=1).median())
    d["sy"] = g.gy.transform(lambda s: s.rolling(SMOOTH_WIN, center=True, min_periods=1).median())
    g = d.groupby("track_id")
    d["speed_px_s"] = (np.hypot(g.sx.diff(), g.sy.diff()) / g.time_s.diff()).round(1)
    return d

def b_summarise(d, types, still_px):
    recs = []
    for tid, t in d.groupby("track_id"):
        dur = t.time_s.iloc[-1] - t.time_s.iloc[0]; plen = np.hypot(t.sx.diff(), t.sy.diff()).sum()
        vt, src, share = types[tid]
        recs.append(dict(track_id=tid, vehicle_type=vt, type_source=src, type_share=share, frames=len(t),
                         entry_time_s=round(t.time_s.iloc[0], 2), exit_time_s=round(t.time_s.iloc[-1], 2),
                         duration_s=round(dur, 2), entry_x=round(t.sx.iloc[0]), entry_y=round(t.sy.iloc[0]),
                         exit_x=round(t.sx.iloc[-1]), exit_y=round(t.sy.iloc[-1]), path_px=round(plen, 1),
                         avg_speed_px_s=round(plen / dur, 1) if dur > 0 else 0,
                         direction=b_direction(t.sx.iloc[-1] - t.sx.iloc[0], t.sy.iloc[-1] - t.sy.iloc[0], still_px)))
    return pd.DataFrame(recs)

# AUTOMATIC ARMS + TURNS 
TOP_BY_VIDEO  = {}       
AUTO_ARMS     = None     
TOP_OF_SCREEN_DEFAULT = None    
TOP_OF_SCREEN = TOP_OF_SCREEN_DEFAULT
MIN_RADIUS    = 0.35     # entry/exit must be >= 35% of the typical arm distance from the centre, else "Incomplete"
THROUGH_DEG   = 45       # heading change below this = Through; above 135 = U-turn; between = Left/Right turn

_SCREEN8 = ["Right", "Top-right", "Top", "Top-left", "Left", "Bottom-left", "Bottom", "Bottom-right"]
_COMPASS8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

def _arm_name(math_deg):
    if TOP_OF_SCREEN is None:
        return _SCREEN8[int(((math_deg % 360) + 22.5) // 45) % 8] + " arm"
    top_bearing = _COMPASS8.index(TOP_OF_SCREEN) * 45
    bearing = (top_bearing + (90 - math_deg)) % 360           # clockwise from north
    return _COMPASS8[int((bearing + 22.5) // 45) % 8] + " arm"

def _turn(hin, hout):
    a = math.degrees(math.atan2(hin[0] * hout[1] - hin[1] * hout[0], hin[0] * hout[0] + hin[1] * hout[1]))
    if abs(a) < THROUGH_DEG:
        return "Through"
    if abs(a) > 180 - THROUGH_DEG:
        return "U-turn"
    return "Left turn" if a > 0 else "Right turn"

def b_auto_arms(veh, d):
    from sklearn.metrics import silhouette_score
    veh = veh.drop(columns=[c for c in ("lane", "entry_lane", "exit_lane", "movement", "lane_method",
                                        "from_arm", "to_arm", "turn") if c in veh])
    mv_ids = set(veh[veh.direction != "Stationary"].track_id)
    paths = {tid: t[["sx", "sy"]].to_numpy() for tid, t in d[d.track_id.isin(mv_ids)].groupby("track_id")}
    out = {tid: ("Stationary", "Stationary", "Stationary") for tid in veh.track_id}
    if len(paths) < 5:
        for tid in paths: out[tid] = ("Unknown", "Unknown", "Incomplete")
    else:
        mids = np.array([p[len(p) // 2] for p in paths.values()])
        cx, cy = np.median(mids[:, 0]), np.median(mids[:, 1])            # intersection centre
        ends = {tid: (p[0], p[-1]) for tid, p in paths.items()}
        vec = lambda pt: np.array([pt[0] - cx, cy - pt[1]])              # image -> math coords (y up)
        allv = np.array([vec(e) for s, e2 in ends.values() for e in (s, e2)])
        r = np.hypot(allv[:, 0], allv[:, 1]); far = r >= MIN_RADIUS * np.median(r)
        U = allv[far] / r[far, None]                                     # unit directions of far ends
        if AUTO_ARMS:
            best_k = AUTO_ARMS
        else:
            scores = {k: silhouette_score(U, KMeans(k, n_init=10, random_state=0).fit_predict(U))
                      for k in range(2, 6) if len(U) > k * 3}
            best_k = max(scores, key=scores.get) if scores else 2
        km = KMeans(best_k, n_init=10, random_state=0).fit(U)
        arm_names = {}
        for i, c in enumerate(km.cluster_centers_):
            nm = _arm_name(math.degrees(math.atan2(c[1], c[0])))
            arm_names[i] = nm if nm not in arm_names.values() else f"{nm} {i}"
        rmin = MIN_RADIUS * np.median(r)
        for tid, (s, e) in ends.items():
            vs, ve = vec(s), vec(e)
            if np.hypot(*vs) < rmin or np.hypot(*ve) < rmin:            # started or ended mid-intersection
                out[tid] = ("Unknown", "Unknown", "Incomplete"); continue
            a_in = arm_names[int(km.predict((vs / np.hypot(*vs))[None])[0])]
            a_out = arm_names[int(km.predict((ve / np.hypot(*ve))[None])[0])]
            out[tid] = (a_in, a_out, _turn(-vs, ve))                     # heading in = toward centre
    veh["from_arm"] = veh.track_id.map(lambda t: out[t][0])
    veh["to_arm"]   = veh.track_id.map(lambda t: out[t][1])
    veh["turn"]     = veh.track_id.map(lambda t: out[t][2])
    veh["lane"] = veh["entry_lane"] = veh.from_arm
    veh["exit_lane"] = veh.to_arm
    veh["movement"] = np.where(veh.turn.isin(["Incomplete", "Stationary"]), veh.turn,
                               veh.from_arm + " -> " + veh.to_arm + " (" + veh.turn + ")")
    veh["lane_method"] = "auto-arms"
    return veh

def b_add_lanes(veh, d, polys, k_routes):
    veh = veh.drop(columns=[c for c in ("lane", "entry_lane", "exit_lane", "movement", "lane_method") if c in veh])
    if polys:
        lab = np.full(len(d), "", dtype=object); P = d[["sx", "sy"]].to_numpy()
        for name, poly in polys.items():
            lab[MPath(poly).contains_points(P) & (lab == "")] = name
        rec = {}
        for tid, l in pd.Series(lab, index=d.index).groupby(d.track_id.values):
            l = l[l != ""]
            rec[tid] = (l.mode().iat[0], l.iat[0], l.iat[-1]) if len(l) else ("Outside lanes",) * 3
        veh["lane"] = veh.track_id.map(lambda t: rec[t][0])
        veh["entry_lane"] = veh.track_id.map(lambda t: rec[t][1])
        veh["exit_lane"] = veh.track_id.map(lambda t: rec[t][2])
        veh["movement"] = np.where(veh.entry_lane == veh.exit_lane, veh.entry_lane, veh.entry_lane + " -> " + veh.exit_lane)
        veh["lane_method"] = "polygon"
    else:
        veh = b_auto_arms(veh, d)                         # no zones drawn -> arms + turns found automatically
    return veh

def clean_and_count(raw, V, W, polys, k_routes):
    still_px, stitch_px = 40 * W / 1920, STITCH_DIST_PX * W / 1920        # pixel thresholds scale with resolution
    d = raw.copy(); d["gx"], d["gy"] = (d.x1 + d.x2) / 2, d.y2
    g = d.groupby("track_id")
    travel = np.hypot(g.gx.transform("max") - g.gx.transform("min"), g.gy.transform("max") - g.gy.transform("min"))
    keep = (g.frame.transform("size") >= MIN_FRAMES) & \
           (travel >= MIN_MOVE_FRAC * (d.x2 - d.x1).groupby(d.track_id).transform("mean"))
    clean = b_smooth(d[keep])
    v0 = b_summarise(clean, {t: b_type_of([t], V) for t in clean.track_id.unique()}, still_px)
    mv = v0[v0.direction != "Stationary"]
    stitches, used = [], set()
    last = {tid: t.tail(10) for tid, t in clean[clean.track_id.isin(mv.track_id)].groupby("track_id")}
    for a in mv.sort_values("exit_time_s").itertuples():
        t = last[a.track_id]; dt = t.time_s.iloc[-1] - t.time_s.iloc[0]
        vx = (t.sx.iloc[-1] - t.sx.iloc[0]) / dt if dt > 0 else 0
        vy = (t.sy.iloc[-1] - t.sy.iloc[0]) / dt if dt > 0 else 0
        cand = mv[(mv.entry_time_s - a.exit_time_s).between(-0.3, STITCH_GAP_S) & (mv.track_id != a.track_id)]
        best = None
        for b in cand.itertuples():
            if b.track_id in used:
                continue
            gap = max(b.entry_time_s - a.exit_time_s, 0)
            dist = math.hypot(b.entry_x - (a.exit_x + vx * gap), b.entry_y - (a.exit_y + vy * gap))
            if dist <= stitch_px and (best is None or dist < best[1]):
                best = (b.track_id, dist)
        if best:
            stitches.append((int(a.track_id), int(best[0]))); used.add(best[0])
    parent = {}
    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x
    for a, b in stitches:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    dd = clean.copy(); dd["orig_id"] = dd.track_id
    dd["track_id"] = dd.track_id.map(lambda t: root(t) if t in parent else t)
    dd = b_smooth(dd.sort_values("conf").drop_duplicates(["track_id", "frame"], keep="last"))
    types = {tid: b_type_of(t.orig_id.unique(), V) for tid, t in dd.groupby("track_id")}
    veh = b_add_lanes(b_summarise(dd, types, still_px), dd, polys, k_routes)
    veh["merged_ids"] = veh.track_id.map(dd.groupby("track_id").orig_id.apply(
        lambda s: ",".join(map(str, sorted(s.unique()))) if s.nunique() > 1 else ""))
    veh["counted"] = veh.direction != "Stationary"
    veh = veh.sort_values("entry_time_s").reset_index(drop=True)
    counted = veh[veh.counted]
    traj = dd[dd.track_id.isin(counted.track_id)].drop(columns="orig_id")
    return veh, counted, traj, len(mv), stitches

def right_turns(counted):
    if "turn" not in counted:
        return None, None, None
    rt = counted[counted.turn == "Right turn"]
    by_arm = pd.crosstab(rt.from_arm, rt.vehicle_type, margins=True, margins_name="TOTAL") if len(rt) else pd.DataFrame()
    full = counted[~counted.turn.isin(["Incomplete", "Stationary"])]
    share = (pd.DataFrame({"vehicles_with_known_turn": full.groupby("from_arm").size(),
                           "right_turns": rt.groupby("from_arm").size()}).fillna(0).astype(int))
    share.loc["TOTAL"] = share.sum()
    share["pct_right_turn"] = (100 * share.right_turns / share.vehicles_with_known_turn.replace(0, np.nan)).round(1)
    cols = [c for c in ["track_id", "vehicle_type", "from_arm", "to_arm", "entry_time_s", "exit_time_s", "speed_kmh",
                        "speed_class", "max_decel_ms2", "max_accel_ms2", "accel_class"] if c in rt]
    return by_arm, share, rt[cols].sort_values("entry_time_s")

def outputs(video, stem, V, veh, counted, traj, polys, n_moving, stitches, prof=None):
    fps, f0, f1, step = V["FPS"], V["F0"], V["F1"], V["FRAME_STEP"]
    pal = plt.cm.tab10.colors
    types_sorted, lanes_sorted = sorted(counted.vehicle_type.unique()), sorted(counted.lane.unique())
    tcol = {t: tuple(int(255 * c) for c in pal[i % 10][::-1]) for i, t in enumerate(types_sorted)}
    vt_of = veh.set_index("track_id").vehicle_type.to_dict(); ln_of = veh.set_index("track_id").lane.to_dict()
    cap = cv2.VideoCapture(video); W, H = int(cap.get(3)), int(cap.get(4))
    mp4 = os.path.join(OUT, f"{stem}_tracked.mp4")
    if MAKE_VIDEO and len(traj) and (REDO or not os.path.exists(mp4)):     # existing video is kept
        scale = 0.5 if W > 1000 else 1.0
        OW, OH = int(W * scale) // 16 * 16, int(H * scale) // 16 * 16
        fs, th_ = max(0.35, W / 1500), max(1, W // 900)
        wr = imageio_ffmpeg.write_frames(mp4, (OW, OH), fps=fps / step,
                                         codec="libx264", pix_fmt_out="yuv420p", quality=7, macro_block_size=16)
        wr.send(None)
        by_frame = {f: t for f, t in traj.groupby("frame")}; trails, seen = defaultdict(list), set()
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for f in range(f0, f1):
            if (f - f0) % step:
                cap.grab(); continue
            ok, fr = cap.read()
            if not ok:
                break
            for name, poly in (polys or {}).items():
                cv2.polylines(fr, [np.array(poly, np.int32)], True, (255, 255, 255), th_)
            for r in by_frame.get(f, pd.DataFrame()).itertuples():
                tid = int(r.track_id); col = tcol[vt_of[tid]]; seen.add(tid)
                trails[tid].append((int(r.sx), int(r.sy)))
                cv2.rectangle(fr, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), col, th_ + 1)
                cv2.putText(fr, f"{tid} {vt_of[tid]} {ln_of[tid]}", (int(r.x1), max(12, int(r.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, col, th_, cv2.LINE_AA)
                pts = trails[tid][-80:]
                for a, b in zip(pts, pts[1:]):
                    cv2.line(fr, a, b, col, th_ + 1)
            cv2.rectangle(fr, (0, 0), (W, int(40 * fs)), (0, 0, 0), -1)
            cv2.putText(fr, f"t={f/fps:6.1f}s  vehicles: {len(seen)}", (8, int(30 * fs)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), th_)
            wr.send(np.ascontiguousarray(cv2.cvtColor(cv2.resize(fr, (OW, OH)), cv2.COLOR_BGR2RGB)))
        wr.close()
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0); ok, bg = cap.read(); cap.release()
    plot_files = []
    for mode, key, keys in (("type", vt_of, types_sorted), ("lane", ln_of, lanes_sorted)):
        col = {k: pal[i % 10] for i, k in enumerate(keys)}
        plt.figure(figsize=(16, 9)); plt.imshow(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
        for tid, t in traj.groupby("track_id"):
            c = col[key[tid]]; plt.plot(t.sx, t.sy, color=c, lw=1.5, alpha=0.8)
            if len(t) > 6:
                plt.annotate("", xy=(t.sx.iloc[-1], t.sy.iloc[-1]), xytext=(t.sx.iloc[-6], t.sy.iloc[-6]),
                             arrowprops=dict(arrowstyle="->", color=c, lw=1.5))
        for k_ in keys:
            plt.plot([], [], color=col[k_], lw=3, label=f"{k_} ({sum(1 for t in counted.track_id if key[t] == k_)})")
        plt.legend(loc="upper right", fontsize=9); plt.axis("off")
        plt.title(f"{stem[:50]}: {len(counted)} vehicles by {mode}")
        p = os.path.join(OUT, f"{stem[:60]}_trajectories_by_{mode}.png")
        plt.savefig(p, dpi=70, bbox_inches="tight"); plt.close(); plot_files.append(p)
    check = pd.DataFrame([dict(video=stem, processed_s=f"{f0/fps:.0f}-{f1/fps:.0f}", moving_tracks=n_moving,
                               split_ids_joined=len(stitches), vehicles_counted=len(counted),
                               stationary_not_counted=int((~veh.counted).sum()),
                               right_turns=int((counted.turn == "Right turn").sum()) if "turn" in counted else None,
                               harsh_braking=int(counted.accel_class.isin(ACCEL_CLASSES[:2]).sum()),
                               harsh_acceleration=int(counted.accel_class.isin([ACCEL_CLASSES[0], ACCEL_CLASSES[2]]).sum()))])
    rt_arm, rt_share, rt_list = right_turns(counted)
    traj_out = traj.merge(veh[["track_id", "vehicle_type", "lane"]], on="track_id")[
        ["track_id", "vehicle_type", "lane", "frame", "time_s", "x1", "y1", "x2", "y2", "sx", "sy", "speed_px_s", "conf"]]
    xlsx = os.path.join(OUT, f"{stem[:60]}_vehicles.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        check.to_excel(xw, sheet_name="Count_Check", index=False)
        pd.crosstab(counted.vehicle_type, "count").rename(columns={"count": "vehicles"}).to_excel(xw, sheet_name="Count_by_Type")
        pd.crosstab(counted.lane, counted.vehicle_type, margins=True, margins_name="TOTAL").to_excel(xw, sheet_name="Count_by_Lane_Type")
        pd.crosstab(counted.movement, counted.vehicle_type, margins=True, margins_name="TOTAL").to_excel(xw, sheet_name="Count_by_Movement")
        pd.crosstab(counted.direction, counted.vehicle_type, margins=True, margins_name="TOTAL").to_excel(xw, sheet_name="Count_by_Direction")
        counted.to_excel(xw, sheet_name="Vehicles", index=False)
        traj_out.to_excel(xw, sheet_name="Trajectories", index=False)
        veh.to_excel(xw, sheet_name="All_Tracks", index=False)
        st, sl, ss, sv = speed_tables(counted)                                     # speed tables (S1)
        st.to_excel(xw, sheet_name="Speed_by_Type")
        sl.to_excel(xw, sheet_name="Speed_by_Route")
        ss.to_excel(xw, sheet_name="Speed_Stats")
        sv.to_excel(xw, sheet_name="Speed_per_Vehicle", index=False)
        spot_check(counted).to_excel(xw, sheet_name="Speed_Spot_Check", index=False)
        at, al, ast, av = accel_tables(counted)                                    # acceleration tables (S1)
        at.to_excel(xw, sheet_name="Accel_by_Type")
        al.to_excel(xw, sheet_name="Accel_by_Route")
        ast.to_excel(xw, sheet_name="Accel_Stats")
        av.to_excel(xw, sheet_name="Accel_per_Vehicle", index=False)
        if prof is not None:
            prof.dropna(subset=["accel_ms2"]).to_excel(xw, sheet_name="Accel_Profile", index=False)
        if rt_list is not None:                                                  # right turns
            rt_arm.to_excel(xw, sheet_name="Right_Turns_by_Arm_Type")
            rt_share.to_excel(xw, sheet_name="Right_Turn_Share")
            rt_list.to_excel(xw, sheet_name="Right_Turn_Vehicles", index=False)
        if "turn" in counted:                                                    # turning movement tables
            full = counted[counted.turn != "Incomplete"]
            pd.crosstab(full.from_arm, full.to_arm, margins=True, margins_name="TOTAL").to_excel(xw, sheet_name="Turn_OD_Matrix")
            pd.crosstab([full.from_arm, full.turn], full.vehicle_type, margins=True, margins_name="TOTAL") \
              .to_excel(xw, sheet_name="Turns_by_Arm_Type")
    # speed chart
    ds = counted.dropna(subset=["speed_kmh"]).sort_values(["lane", "speed_kmh"]).reset_index(drop=True)
    if len(ds):
        plt.figure(figsize=(max(10, 0.18 * len(ds)), 5))
        plt.bar(range(len(ds)), ds.speed_kmh, color=[CLS_COL[c] for c in ds.speed_class], width=0.9)
        plt.axhline(LOW_SPEED_KMH, color="#1565c0", ls=":")
        for i in ds.index[ds.groupby("lane").cumcount() == 0]:
            plt.axvline(i - 0.5, color="grey", lw=0.8); plt.text(i, ds.speed_kmh.max(), ds.lane[i], fontsize=8, va="top")
        plt.xticks([]); plt.ylabel("speed (km/h, size-scaled)"); plt.title(f"{stem[:50]}: speed per vehicle")
        p = os.path.join(OUT, f"{stem[:60]}_speed.png"); plt.savefig(p, dpi=70, bbox_inches="tight"); plt.close()
        plot_files.append(p)
    if prof is not None:                                                         # acceleration charts (S1)
        plot_files += accel_charts(prof, counted, bg, stem[:50], os.path.join(OUT, stem[:60]))
    if rt_list is not None and len(rt_list):                                     # right-turn chart
        fig, ax = plt.subplots(1, 2, figsize=(16, 5))
        rt_arm.drop(index="TOTAL", columns="TOTAL").plot.bar(stacked=True, ax=ax[0], colormap="tab10")
        ax[0].set_title(f"{stem[:40]}: {len(rt_list)} right-turning vehicles by approach arm"); ax[0].set_ylabel("vehicles")
        ax[0].tick_params(axis="x", rotation=0)
        sh = rt_share.drop(index="TOTAL")
        ax[1].bar(sh.index, sh.pct_right_turn, color="#ef6c00")
        for i, (pc, n_) in enumerate(zip(sh.pct_right_turn, sh.right_turns)):
            ax[1].text(i, (pc if pc == pc else 0) + 0.5, f"{n_}", ha="center")
        ax[1].set_ylabel("% of vehicles from that arm"); ax[1].set_title("Share of right turns per approach (label = count)")
        p = os.path.join(OUT, f"{stem[:60]}_right_turns.png"); fig.savefig(p, dpi=70, bbox_inches="tight"); plt.close(fig)
        plot_files.append(p)
    wb = load_workbook(xlsx); ws = wb.create_sheet("Plots"); row = 1
    for p in plot_files:
        ws.add_image(XLImage(p), f"A{row}"); row += 40
    wb.save(xlsx)
    return xlsx

ARMS = ["N", "E", "S", "W"]          
LEFT_HAND_TRAFFIC = True             # Australia = True (drive on the left)

def b_turn_type(entry, exit_):
    try:
        a, ra = str(entry).split()[:2]
        b, rb = str(exit_).split()[:2]
    except ValueError:
        return "Incomplete"
    if ra != "Approach" or rb != "Exit" or a not in ARMS or b not in ARMS:
        return "Incomplete"
    d = (ARMS.index(b) - ARMS.index(a)) % 4
    names = {0: "U-turn", 1: "Left turn", 2: "Through", 3: "Right turn"}
    if not LEFT_HAND_TRAFFIC:
        names = {0: "U-turn", 1: "Right turn", 2: "Through", 3: "Left turn"}
    return names[d]

def process_one(video):
    stem = os.path.splitext(os.path.basename(video))[0]
    cap = cv2.VideoCapture(video); W = int(cap.get(3)); cap.release()
    imgsz = (640 if W <= 720 else 960) if AUTO_IMGSZ else IMGSZ
    polys = LANES_BY_VIDEO.get(stem, {})
    globals()["TOP_OF_SCREEN"] = TOP_BY_VIDEO.get(stem, TOP_OF_SCREEN_DEFAULT)   # compass naming for this camera
    if PROGRESS_CALLBACK: PROGRESS_CALLBACK(0)
    raw, V = track_video(video, stem, imgsz)
    if PROGRESS_CALLBACK: PROGRESS_CALLBACK(76)
    if raw.empty:
        raise RuntimeError("no vehicles detected")
    veh, counted, traj, n_moving, stitches = clean_and_count(raw, V, W, polys, ROUTES_BY_VIDEO.get(stem, AUTO_ROUTES))
    if PROGRESS_CALLBACK: PROGRESS_CALLBACK(82)
    cap_h = cv2.VideoCapture(video)
    H = int(cap_h.get(4))
    cap_h.release()
    counted, prof = add_speed_kmh(counted, traj, V["FPS"], V["FRAME_STEP"], W, H, return_profile=True)   # S1
    if polys:                                                                    # turning movements (needs B0 zones)
        counted = counted.copy()
        counted["from_arm"] = counted.entry_lane.astype(str).str.split().str[0]
        counted["to_arm"]   = counted.exit_lane.astype(str).str.split().str[0]
        counted["turn"]     = [b_turn_type(a, b) for a, b in zip(counted.entry_lane, counted.exit_lane)]
    if PROGRESS_CALLBACK: PROGRESS_CALLBACK(88)
    xlsx = outputs(video, stem, V, veh, counted, traj, polys, n_moving, stitches, prof)
    if PROGRESS_CALLBACK: PROGRESS_CALLBACK(98)
    counted = counted.assign(video=stem)
    counted.to_csv(os.path.join(OUT, f"{stem[:60]}_vehicles.csv"), index=False)
    prof.dropna(subset=["accel_ms2"]).assign(video=stem).to_csv(os.path.join(OUT, f"{stem[:60]}_accel_profile.csv"), index=False)
    return counted, xlsx
print("batch functions ready")


def run_full_analysis(video_path, progress=None, output_root=None):
    """Run notebook B2 complete single-video pipeline; returns GUI-friendly outputs."""
    global OUT, TRACKER, DEVICE, PROGRESS_CALLBACK, REDO
    video_path = Path(video_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    for p in (DETECT_MODEL, TYPE_MODEL):
        if not Path(p).is_file():
            raise FileNotFoundError(f'Missing model: {p}')
    root = Path(output_root) if output_root else Path.home() / 'Documents' / 'Traffic Analysis Studio' / 'outputs'
    # Separate results per video; distinct input with same stem may overwrite on repeat.
    outdir = root / video_path.stem
    outdir.mkdir(parents=True, exist_ok=True)
    OUT = str(outdir)
    TRACKER = os.path.join(OUT, 'bytetrack_custom.yaml')
    Path(TRACKER).write_text('tracker_type: bytetrack\ntrack_high_thresh: 0.25\ntrack_low_thresh: 0.1\nnew_track_thresh: 0.3\ntrack_buffer: 75\nmatch_thresh: 0.8\nfuse_score: True\n', encoding='utf-8')
    DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    PROGRESS_CALLBACK = progress
    REDO = True
    try:
        counted, xlsx = process_one(str(video_path))
        files = sorted(outdir.iterdir())
        graph_paths = [str(p) for p in files if p.suffix.lower() == '.png']
        video_outputs = [str(p) for p in files if p.suffix.lower() == '.mp4']
        csv_outputs = [str(p) for p in files if p.suffix.lower() == '.csv']
        if progress: progress(100)
        return {'counted': counted, 'excel': str(xlsx), 'graphs': graph_paths,
                'annotated_video': next((p for p in video_outputs if p.endswith('_tracked.mp4')), None),
                'csv_files': csv_outputs, 'output_dir': str(outdir), 'device': DEVICE}
    finally:
        PROGRESS_CALLBACK = None
