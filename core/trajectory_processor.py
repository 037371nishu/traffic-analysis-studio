
from pathlib import Path
import pandas as pd
import numpy as np


REQUIRED_COLUMNS = [
    "frame", "time_s", "track_id", "conf",
    "x1", "y1", "x2", "y2"
]


def extract_trajectories(csv_path, output_dir="outputs"):
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Convert relevant columns to numeric types.
    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS).copy()

    # Ensure bounding-box coordinates are valid.
    df = df[
        (df["x2"] > df["x1"]) &
        (df["y2"] > df["y1"])
    ].copy()

    df["track_id"] = df["track_id"].astype(int)
    df["frame"] = df["frame"].astype(int)

    # Calculate bounding-box centre.
    df["center_x"] = (df["x1"] + df["x2"]) / 2
    df["center_y"] = (df["y1"] + df["y2"]) / 2

    # Bottom-centre is also useful for road-plane analysis.
    df["bottom_x"] = df["center_x"]
    df["bottom_y"] = df["y2"]

    # Sort each vehicle's observations chronologically.
    df = df.sort_values(
        ["track_id", "frame"]
    ).reset_index(drop=True)

    # Remove duplicate detections for the same ID and frame,
    # retaining the highest-confidence observation.
    df = (
        df.sort_values(
            ["track_id", "frame", "conf"],
            ascending=[True, True, False]
        )
        .drop_duplicates(
            subset=["track_id", "frame"],
            keep="first"
        )
        .sort_values(["track_id", "frame"])
        .reset_index(drop=True)
    )

    grouped = df.groupby("track_id", sort=True)

    # Measure time between consecutive observations.
    df["previous_time_s"] = grouped["time_s"].shift(1)
    df["previous_x"] = grouped["center_x"].shift(1)
    df["previous_y"] = grouped["center_y"].shift(1)

    df["delta_t"] = df["time_s"] - df["previous_time_s"]
    df["delta_x"] = df["center_x"] - df["previous_x"]
    df["delta_y"] = df["center_y"] - df["previous_y"]

    df["distance_pixels"] = np.sqrt(
        df["delta_x"] ** 2 + df["delta_y"] ** 2
    )

    # Pixel displacement per second is not real-world speed.
    df["pixel_speed"] = np.where(
        df["delta_t"] > 0,
        df["distance_pixels"] / df["delta_t"],
        np.nan
    )

    # Generate a summary for each raw tracking ID.
    summary = grouped.agg(
        first_frame=("frame", "min"),
        last_frame=("frame", "max"),
        first_time_s=("time_s", "min"),
        last_time_s=("time_s", "max"),
        observations=("frame", "count"),
        average_confidence=("conf", "mean"),
    ).reset_index()

    summary["duration_s"] = (
        summary["last_time_s"] -
        summary["first_time_s"]
    )

    # Flag short tracks for review, but don't delete them.
    summary["short_track"] = summary["observations"] < 5

    trajectory_path = (
        output_dir / f"{csv_path.stem}_trajectories.csv"
    )
    summary_path = (
        output_dir / f"{csv_path.stem}_track_summary.csv"
    )

    df.to_csv(trajectory_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nTRAJECTORY EXTRACTION COMPLETED")
    print("-" * 40)
    print("Observations:", len(df))
    print("Raw tracking IDs:", len(summary))
    print(
        "Short tracks (<5 observations):",
        int(summary["short_track"].sum())
    )
    print("Trajectory file:", trajectory_path)
    print("Track summary:", summary_path)

    return df, summary


if __name__ == "__main__":
    extract_trajectories(
        "outputs/test_video_4_stage1_raw_tracks.csv"
    )
