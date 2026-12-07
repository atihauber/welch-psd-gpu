# Welch power spectral density on the GPU

Welch PSD estimation for many time series at once, written with Numba CUDA kernels and CuPy's cuFFT, and
measured on a Jetson Orin Nano Super. I built it as my course project for GPU Programming (University of
Pannonia, AI Informatics MSc, December 2026). The topic was my own choice, not one from the course's list.

**Report:** [atihauber.github.io/welch-psd-gpu](https://atihauber.github.io/welch-psd-gpu/)
([PDF](docs/report.pdf)). It covers the method, the design of each variant, how I checked accuracy, the
measurements, a roofline analysis and the bugs I ran into.

## Results

The input is 512 time series of 131 072 samples each (91 days of per-minute DNS query counts). On the Orin,
for all 512 rows:

| Method | Time [ms] | vs. scipy |
|---|---:|---:|
| `scipy.signal.welch` (CPU, float64) | 2814 | 1× |
| `cupyx.scipy.signal.welch` (GPU) | 218.4 | 12.9× |
| my best variant (`streams`) | 41.1 | 68.4× |

My best variant is 5.3 times faster than `cupyx` at N = 512 and about 4 times faster at N = 1 (`graph`,
0.5 ms against 1.9 ms). Every variant matches scipy to within 7.5·10⁻⁷ relative error.

![Speedup over the sequential version](results/figures/speedup.png)

What made the difference:

- **Kernel fusion.** Slicing, mean subtraction and windowing run in one kernel, squaring and averaging in
  another. My kernel time at N = 128 fell from 23.3 to 8.0 ms.
- **Pinned memory.** The host-to-device copy fell from 9.3 to 2.8 ms.
- **Streams and CUDA Graphs.** With 3 streams the copy of one chunk overlaps the kernels of another; this
  wins from N = 128 up. For small N a single graph launch wins.
- **No allocation inside the timed call.** Per-call `cudaMalloc` synchronizes the streams and made the
  times swing by 20 to 40% between runs. Preallocating the buffers once fixed both.

The whole task is memory-bound. `cupyx` runs the same cuFFT, but it makes 10 full passes over memory per
call, and the FFT is only 6.1% of its GPU time. On the roofline my fused averaging kernel and cuFFT both run
above 90% of the bandwidth limit.

## Limitations

- One machine, one integrated GPU (CPU and GPU share memory, so a "host-to-device copy" never crosses PCIe).
- One configuration: Hann window, 50% overlap, constant detrend, float32. `nperseg` is swept from 256 to
  4096 for a few variants only.
- Times are medians of repeated runs. The spread is not reported. I compared against an earlier full run:
  the variants agree within 1.7% for N ≥ 128, but differ by up to 19% at N ≤ 16, where times are a few ms.

## Running it

**Colab:** open `welch_psd_gpu.ipynb`, pick a GPU runtime and run all cells. The notebook downloads the
input (about 256 MB) from Google Drive with `gdown`. On a T4 the times will differ from the Orin's.

**Locally or on a Jetson:** you need an NVIDIA GPU, CUDA, and the packages in `requirements.txt`
(a `pip freeze` of the Orin's environment). From the repo root:

```bash
pip install -r requirements.txt jupyter
jupyter nbconvert --to notebook --execute --inplace welch_psd_gpu.ipynb
```

The two Nsight Systems cells need `nsys` on the `PATH`; they are skipped without it. For the numbers in
the report I rebooted the Orin, ran `sudo jetson_clocks` and kept everything else idle.
`scripts/orin.sh` runs the notebook on a Jetson that mounts this folder over sshfs, so the results land
here directly; the header of the script explains the settings.

## The data

`data/real_counts_512_f32.npy` is a 512 × 131 072 float32 matrix: per-minute query counts for the 512 most
frequent domains in my household's DNS log. It holds counts only, no domain names or timestamps. It is
not in the repo; the notebook fetches it from
[Google Drive](https://drive.google.com/file/d/1z6263v4hjzyRkRa1iHStO45QVMSEAzzU/view).

## Layout

| Path | Contents |
|---|---|
| `welch_psd_gpu.ipynb` | the code and the measurements, executed on the Orin |
| `results/results.json` | every number the report quotes, by name |
| `results/figures/` | figures written by the notebook |
| `results/welch_streams.py`, `results/welch_streams_profile_cuda_gpu_trace.csv` | the profiled `streams` script and its Nsight trace |
| `evidence/` | earlier runs the report cites (before buffer preallocation, a repeat run, the streams bug); these are in Hungarian |
| `report/` | report source (pandoc Markdown), static figures and `build.sh` |
| `docs/` | the built report: `index.html` for GitHub Pages and `report.pdf` |
| `scripts/` | running the notebook on a Jetson |

## Building the report

`report/build.sh` needs pandoc, Node with the `katex` package, and WeasyPrint (no LaTeX). It writes a
self-contained `docs/index.html` (math rendered to HTML, fonts and images embedded) and `docs/report.pdf`.
The paths to the tools are set at the top of the script.

## License

MIT, see [LICENSE](LICENSE).
