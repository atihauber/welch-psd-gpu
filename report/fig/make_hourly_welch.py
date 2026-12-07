"""Welch spectrum of the hourly DNS query count (report/fig/hourly_welch.png).

Usage: python make_hourly_welch.py [path/to/real_counts_512_f32.npy]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "../../data/real_counts_512_f32.npy"
OUT = HERE / "hourly_welch.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default=str(DEFAULT_DATA),
                        help="512 x N float32 array of per-minute query counts")
    args = parser.parse_args()

    counts = np.load(args.data, mmap_mode="r")
    per_minute = counts.sum(axis=0, dtype=np.float64)
    n_hours = per_minute.size // 60
    hourly = per_minute[: n_hours * 60].reshape(n_hours, 60).sum(axis=1)

    f, pxx = welch(hourly, fs=1.0, nperseg=24 * 7 * 4, detrend="linear")

    fig, ax = plt.subplots()
    ax.loglog(1 / f[1:], pxx[1:])
    for period, label in [(12, "12 h"), (24, "24 h"), (168, "1 week")]:
        ax.axvline(period, color="grey", linestyle="--")
        ax.text(period, 0.98, label, transform=ax.get_xaxis_transform(),
                rotation=90, ha="right", va="top", fontsize=8, color="grey")
    ax.set_xlabel("period (hours, log scale)")
    ax.set_ylabel("power spectral density (log scale)")
    ax.set_title("Welch spectrum of the hourly DNS query count")
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
