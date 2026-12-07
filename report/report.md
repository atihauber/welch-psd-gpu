---
title: "Welch power spectral density estimation on the GPU"
subtitle: "GPU Programming (VEMIVIM156G) course project, University of Pannonia, Faculty of Information Technology"
author: "Attila Hauber"
date: "AI Informatics MSc (part-time), December 2026"
lang: en
bibliography: refs.bib
csl: ieee.csl
link-citations: true
---

## 1. Problem specification

For this project I chose power spectrum estimation with Welch's method from the digital signal processing algorithms. I had already used the method this semester in my Supervised Machine Learning course project, where I applied it to this data to check whether a household's DNS queries show periodicity. Figure 1 shows the hourly spectrum.

![Welch spectrum of the household's hourly DNS query count (sum of the 512 most frequent domains, the same data as the main measurements). The dashed lines mark the 12-hour, 24-hour and 1-week periods.](fig/hourly_welch.png){width=60%}

Welch's method [@kth_dsp_lec5; @welch1967], the overlapping, windowed version of Bartlett's averaged periodogram [@bartlett1950], splits the signal into overlapping segments, windows each segment, and estimates the power spectral density from the average of the segment spectra.

I took the algorithm from a freely available source, slide 50 of the KTH digital signal processing lecture [@kth_dsp_lec5]; I have no access to the original paper [@welch1967]. The parameters and the normalization follow the definition of `scipy.signal.welch` [@scipy_welch]. A freely available derivation of the normalization and the one-sided doubling is equation (24) of Heinzel et al. [@heinzel2002]; there the DC and Nyquist frequencies are doubled too, while scipy and my own code leave these two out. For the signal $x[n]$ ($L$ samples, segment length $M$, step $S = M/2$, number of segments $K = \lfloor (L-M)/S \rfloor + 1$), with sampling frequency $f_s$ and Hann window $w[m]$, the one-sided estimate is ($j = 1 \dots M/2 - 1$; there is no doubling at $j = 0$ and $j = M/2$):

$$
\hat{P}(f_j) = \frac{2}{K\, f_s \sum_{m=0}^{M-1} w[m]^2} \sum_{k=0}^{K-1} \left| \sum_{m=0}^{M-1} w[m]\,\bigl(x_k[m] - \bar{x}_k\bigr)\, e^{-2\pi i\, jm/M} \right|^2, \qquad f_j = \frac{j\, f_s}{M},
$$

where $x_k[m] = x[kS + m]$ is the $k$-th segment and $\bar{x}_k$ is its mean.

The data is a matrix built from a household's DNS log: the per-minute query count of the 512 most frequent domains over 131 072 consecutive minutes (about 91 days). The measurements were run on these 512 rows (N ≤ 512).

The goal of the project is to compare the existing solutions (scipy, cupyx) with my own implementation of Welch's method and with its optimization using the tools taught in the course. The algorithm performs element-wise operations on a large matrix and then a batched FFT, which makes the whole thing memory-bound. That makes it a good subject for the memory optimizations covered in class (coalesced access, shared memory, pinned memory, streams, CUDA Graph); the roofline analysis in Section 6 shows that it is indeed memory-bound.

Welch estimation is used for, among other things:

1. **Network security:** detecting periodic, automated DNS traffic (botnets); the idea for this project also came from such a botnet detection project based on DNS traffic [@kwon2016psybog].
2. **Gravitational-wave detection:** estimating the spectrum of detector noise and whitening the signal [@ligo2020noise].
3. **Machine learning:** extracting spectral features from time series [@aburakhia2024].
4. **Radio astronomy:** averaged power spectra of many channels in real time, on the GPU [@chennamangalam2014; @merry2023].

| Existing solution | Runs on | Characteristics |
|---|---|---|
| `scipy.signal.welch` [@scipy_welch] | CPU | the reference; general (any window, detrend, axis) |
| `cupyx.scipy.signal.welch` [@cupyx_welch] | GPU (CuPy) | the successor of cuSignal [@cusignal_rsn], the scipy API on the GPU: general element-wise operations and cuFFT [@cufft], each step in a separate pass |
| GPU spectrometers, channelizers [@chennamangalam2014; @merry2023] | GPU (CUDA) | FFT, \|X\|² and averaging in fused kernels optimized for memory bandwidth |

Table: Existing parallel implementations. Like the third row, my version fuses the steps (except the FFT, which cuFFT does), for a single fixed configuration; I compare it with the first two.

## 2. The sequential algorithm

![Welch's method on slide 50 of the KTH lecture [@kth_dsp_lec5]. On the slide $L$ is the segment length, $D$ the step and $N$ the signal length (in this document $M$, $S$, $L$). The marks: **(1)** segmentation, $x_k(n) = x(kD + n)$; **(2)** windowing, $w(n)$ (Hann here); **(3)** Fourier transform and squaring, $|\mathcal{F}\{\cdot\}|^2$; **(4)** normalization, $1/(LU)$ with $U = \frac{1}{L}\sum w(n)^2$; **(5)** averaging over the $K$ segments, $\frac{1}{K}\sum_k$.](fig/welch_formula_slide.png){width=80%}

The sequential version is the `welch_sequential` function of the notebook; its comments refer to the marks in the figure. In outline:

```python
for i in range(N):                        # time series
    acc = 0
    for k in range(K):                    # segments, step S = M/2
        seg = x[i, k*S : k*S + M]         # (1) slicing
        seg = (seg - seg.mean()) * w      # (2) subtract mean, Hann window
        acc += abs(rfft(seg)) ** 2        # (3) FFT, squaring
    P[i] = acc * scale / K                # (4) normalization, (5) averaging
    P[i, 1:-1] *= 2                       # one-sided spectrum
```

| Step | Time in the profile |
|---|---:|
| (1) slicing the segment | 5.2% |
| (2) subtracting the mean, Hann window | 35.8% |
| (3) rFFT | 48.4% |
| (3) \|X\|², summation | 10.5% |

Table: The steps and their share of the time in the sequential version (N = 16 rows; the version is slow, so I did not profile it at larger N; [@meres_orin]: `sequential_profile_percent`).

## 3. Parallelization strategies and challenges

According to the sequential profile (Section 2), 48.4% of the time is the FFT and 35.8% is mean subtraction and windowing. There is a ready, optimized library for the FFT (cuFFT), so my own work targets the other, element-wise steps and the data moving between them.

| Level | What is parallel | Tool from the course |
|---|---|---|
| row × segment × sample | all independent; one block per segment | grid, block, thread [@kurzus_ora2] |
| reduction | the segment mean; averaging over segments | shared memory reduction [@kurzus_ora4; @kurzus_ora5, p. 16] |
| FFT | one batched call for all segments | cuFFT [@kurzus_ora6; @cufft] |

Table: The parallelizable parts of the algorithm. I did not write my own FFT.

| Challenge | Why | Course recommendation [@kurzus_ora5, p. 16] | Variant |
|---|---|---|---|
| memory-bound | my kernels perform 0.25–0.5 FLOP per byte, the Orin's ridge point is 20.4 FLOP/byte [@williams2009roofline; @kurzus_ora5, pp. 8–9] | fewer global memory operations, kernel fusion; coalesced access (p. 13; [@cuda_bestpractices]) | `fused` |
| overlapping segments | at 50% overlap every sample goes into two segments, so the sliced matrix is twice the size of the input | kernel fusion: slicing, mean and window in one kernel, the matrix is written once | `fused` (`prep_kernel`) |
| host–device copy | 256 MB of input at N = 512 | reduce transfers; streams, overlap (pp. 25–35) | `pinned`, `streams`, `managed` |
| small N | little work, launch and allocation dominate | CUDA Graph (pp. 45–53) | `graph` |

Table: The performance-critical parts, the course recommendations and the variants built on them. The measurements revealed one more cost, the per-call memory allocation (Section 6).

## 4. The GPU implementation

I built the optimization steps on top of each other, following the order presented in the course [@kurzus_ora5, pp. 16–53]. I departed from it only for managed memory: there is no explicit copy there, so streams would have had nothing to overlap. For this reason I did not build a streams variant on this branch, and so no graph variant either, which I could have compared with the streams one.

![How the GPU variants build on each other: each arrow is an added technique.](fig/variants.svg){width=100%}

| Variant | Technique |
|---|---|
| `basic` | five kernels and cuFFT; the segments in one (N·K) × M matrix, a single cuFFT call |
| `fused` | `prep_kernel` (slicing, mean, window) and `power_avg_kernel` (\|X\|², averaging) |
| `pinned` | page-locked host memory [@numba_memory] |
| `streams` | chunks of 32 rows, 3 streams in rotation; copying one chunk overlaps with computing another |
| `graph` | stream capture [@cupy_stream], preallocated buffers |
| `managed` | no explicit copy (unified memory) |

Table: The GPU variants. Section 6 shows their measured effect. The 3 streams of `streams` cover the three stages of copy, compute and copy back; chunks of 32 rows give 4 chunks at N = 128 and 16 chunks at N = 512. I did not tune the chunk size or the number of streams.

| Kernel | Variant | Task | Launch |
|---|---|---|---|
| `segment_kernel` | `basic` | slicing the segments into the (N·K) × M matrix | one thread per element, 256/block |
| `mean_kernel` | `basic` | mean per segment | one thread per segment |
| `detrend_window_kernel` | `basic` | subtract mean, Hann window | one thread per element |
| `power_kernel` | `basic` | \|X\|² | one thread per element |
| `average_kernel` | `basic` | averaging, scaling, one-sided ×2 | one thread per (row, frequency) pair |
| `prep_kernel` | `fused` and those built on it | slicing, mean, window in one | N·K blocks × 256 threads, 1 KB shared memory for the reduction |
| `power_avg_kernel` | the same | \|X\|², averaging, scaling | one thread per (row, frequency) pair, loop over the K segments; 256/block |
| cuFFT (`rfft`) | all | batched real FFT | library |

Table: The kernels and their launch configuration. The block size of `power_avg_kernel` is based on the measurement in Section 6; `prep_kernel` uses the same number of threads, each thread sums 4 elements of a 1024-long segment, and the tree reduction takes 8 steps.

`prep_kernel` processes one segment per block: the threads form partial sums with coalesced reads, sum these with a tree reduction in shared memory, and then the same threads subtract the mean and apply the window [@kurzus_ora4; @kurzus_ora5, p. 16]:

```python
acc = float32(0)                      # (1) partial sum, coalesced read
j = tid
while j < nperseg:
    acc += x[n, start + j]
    j += cuda.blockDim.x
s_sum[tid] = acc                      # (2) reduction in shared memory
cuda.syncthreads()
stride = cuda.blockDim.x // 2
while stride > 0:
    if tid < stride:
        s_sum[tid] += s_sum[tid + stride]
    stride //= 2
    cuda.syncthreads()
mean = s_sum[0] / float32(nperseg)
j = tid                               # (3) subtract mean, window, write
while j < nperseg:
    segs[r, j] = (x[n, start + j] - mean) * w[j]
    j += cuda.blockDim.x
```

## 5. Numerical correctness against a reference implementation

The absolute difference depends on the magnitude of the spectrum, so as the measure of accuracy I used the relative error against the scipy function, on the first 16 time series. The error of the $i$-th series is the largest absolute difference between the GPU and the reference estimate, relative to the maximum of the reference; the reported value is the worst row. The relative error idea comes from benchFFT [@fftw_accuracy], which uses the rms norm; the max-norm version is my choice:

$$
\varepsilon_i = \frac{\max_j \left| \hat{P}^{\mathrm{GPU}}_i(f_j) - \hat{P}^{\mathrm{ref}}_i(f_j) \right|}{\max_j \hat{P}^{\mathrm{ref}}_i(f_j)}, \qquad \varepsilon = \max_i \varepsilon_i < 10^{-4}\ \text{(float32)}.
$$

I also checked for each row whether the peak of the spectrum (excluding zero frequency) is at the same frequency in both estimates; the "Peak matches" column of the table shows this.

The unit roundoff of float32 is $u = 2^{-24} \approx 6\cdot 10^{-8}$ (machine epsilon is $2^{-23} \approx 1.2\cdot 10^{-7}$) [@goldberg1991]. For summing the $K = 255$ nonnegative segment terms, the worst-case relative error bound is about $(K-1)\,u \approx 1.5\cdot 10^{-5}$ ([@higham2002], Chapter 4); the FFT error is smaller and grows only with $\log M$ ([@higham2002], Chapter 24). For the $M = 1024$-term sum of the segment mean, the bound is $(M-1)\,u \approx 6\cdot 10^{-5}$ with sequential summation (`basic`) and about $6\cdot 10^{-7}$ with tree reduction ($\log_2 M = 10$ levels); both are below the tolerance. The $10^{-4}$ is above this bound, while a normalization error would land well above the tolerance: if, for example, I divided by $K-1$ segments instead of $K$, the difference would be $1/255 \approx 3.9\cdot 10^{-3}$.

| Variant | $\varepsilon$ | Peak matches |
|---|---:|---|
| sequential | 5.5·10^−7^ | 16/16 |
| `basic` | 7.5·10^−7^ | 16/16 |
| `fused` | 7.5·10^−7^ | 16/16 |
| `pinned` | 7.5·10^−7^ | 16/16 |
| `streams` | 7.5·10^−7^ | 16/16 |
| `graph` | 7.5·10^−7^ | 16/16 |
| `managed` | 7.5·10^−7^ | 16/16 |
| `cupyx` | 3.9·10^−7^ | 16/16 |

Table: Difference from the float64 result of `scipy.signal.welch` [@scipy_welch]. Source: [@meres_orin]: `accuracy`.

![Top: the spectrum of the first time series with every method; the curves overlap. Bottom: the difference from scipy, relative to the maximum of the spectrum; every method is at least two orders of magnitude below the tolerance everywhere, and the largest difference occurs at the lowest frequencies (where the values are largest). The results of the six GPU variants are bit-identical, even though `basic` computes with different kernels (sequential mean instead of tree reduction). The reason is that the input consists of integers: the sum of 1024 integers is exact in float32, and so is the division by 1024, so the mean does not depend on the order of summation; the other steps compute in the same order on both paths. With general float32 data the results could differ in the last bits. Source: [@meres_orin]: `gpu_variants_bit_identical`.](../results/figures/spectrum.png){width=85%}

## 6. Performance results and evaluation

**Limitations.** The architecture matters here: the Jetson Orin Nano has an integrated GPU with shared memory. The host–device copy stays within memory, and the `managed` variant has no copy at all. On a discrete GPU, such as a T4, every host–device transfer goes through the PCI Express bandwidth, so the ranking of the variants could differ there, especially for `managed`. I did not record the spread, only the median.

| Measurement conditions | |
|---|---|
| Platform | Jetson Orin Nano Super, 8 SMs, shared 8 GB, 102.4 GB/s [@jetson_super] |
| State | after a reboot and `jetson_clocks` (fixed, maximum clock), GPU 1020 MHz ([@meres_orin]: `gpu`) |
| Method | wall-clock time including copies; 1 warm-up and the median of 15 runs (scipy 3, sequential 1 run) |
| Buffers | preallocated `BufferPool`, the measured time contains no per-call allocation |
| Repeatability | the GPU variants of the reported run [@meres_orin] and of an earlier full run [@meres_regi], In [20] differ by at most 1.7% at N = 128 and 512; at N ≤ 16 (times of a few ms) the difference reaches 19% (`managed`, N = 16: 2.0 against 2.4 ms) |
| Scope | one machine, single-threaded CPU reference, at most 512 rows; number of streams and chunk size untuned |

![The flow of one measurement (the `measure` function of the notebook). Only the `managed` variant uses the `setup` step.](fig/measurement_flow.png){width=70%}

::: bug
**`managed` looked too fast.** The measured time was unrealistically small, because after the warm-up call the data was already on the GPU side, and the measured calls did not have to bring it over. So before every measured run, outside the measured time, I rewrite the input (the `setup` parameter of the `measure` function). This way every run starts from the same state, and the measured time of `managed` includes the data transfer, just as it includes the copy for the other variants.
:::

| N | seq. | scipy | cupyx | `basic` | `fused` | `pinned` | `streams` | `graph` | `managed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.5 | 4.9 | 1.9 | 2.3 | 1.6 | 1.5 | 1.6 | **0.5** | 0.9 |
| 16 | 273.7 | 87.3 | 7.4 | 5.5 | 3.6 | 2.6 | 2.1 | **1.8** | 2.4 |
| 128 | 2182 | 707.6 | 53.7 | 35.3 | 19.9 | 13.2 | **10.9** | 12.1 | 12.1 |
| 512 | 8725 | 2814 | 218.4 | 137.8 | 73.2 | 48.4 | **41.1** | 47.4 | 44.3 |
| speedup vs. seq., N = 512 | 1× | 3.1× | 39.9× | 63.3× | 119.2× | 180.2× | 212.1× | 184.2× | 197.1× |
| speedup vs. scipy, N = 512 | – | 1× | 12.9× | 20.4× | 38.4× | 58.1× | 68.4× | 59.4× | 63.6× |

Table: Run time (ms, median) and speedup (from the unrounded times in the notebook); [@meres_orin]: `times_ms`; bold marks the fastest GPU variant in each row. At N ≤ 16 `graph` wins (a single launch), at N ≥ 128 `streams` wins (overlap).

![Speedup over the sequential version, for every variant and N. From N ≥ 128 the curves are flat: the run time grows linearly with the number of rows. Source: [@meres_orin]: `times_ms`.](../results/figures/speedup.png){width=75%}

| Step | Measured phase (N = 128) | Before [ms] | After [ms] |
|---|---|---:|---:|
| kernel fusion (`basic` → `fused`) | time of my kernels | 23.3 | 8.0 |
| pinned memory (`fused` → `pinned`) | host–device copy | 9.3 | 2.8 |

Table: The two steps with the largest effect, in phase times; the FFT (2.8–2.9 ms) is unchanged. Each pair was measured in the same cell: [@meres_orin]: `phases_n128_kernel_fusion`, `phases_n128_pinned`.

![Host–device copy bandwidth as a function of data size. From pinned memory 27.8 GB/s at 256 MB, from pageable memory 8.0 GB/s. On the Orin the CPU and the GPU use the same physical memory, so this is a copy within memory and no PCIe transfer takes place: every byte is both read and written, so 27.8 GB/s means about 56 GB/s of memory traffic, about 54% of the 102.4 GB/s theoretical bandwidth. Source: [@meres_orin]: `h2d_GBps`.](../results/figures/h2d.png){width=62%}

![Nsight Systems timeline, `streams`, N = 128 (three consecutive calls after a warm-up call, 4 chunks per call on 3 streams; the capture records only these three, between `cudaProfilerStart` and `cudaProfilerStop`). Copying one chunk runs in parallel with the kernels of another stream; when this happens the copy stretches from 0.6 ms to 0.9–1.5 ms, because they share the bandwidth of the common memory. Source: [@meres_orin]: `streams_timeline_n128`.](../results/figures/streams_timeline.png){width=100%}

::: bug
**`streams` did not overlap.** Before the fix, the streams on the Nsight timeline ran one after another, without overlap. From the start, the CuPy FFT result was passed to the Numba kernel (`power_avg_kernel`) through `cuda.as_cuda_array(spec)`; by default (`sync=True`) this waits for the end of the array's stream [@numba_cai], so every chunk waited for the previous one. Now I call `cuda.as_cuda_array(spec, sync=False)`; this is safe because cuFFT and the kernel run on the same stream (the CuPy call is inside the `with cupy_stream(s)` block). This raised the overlap between the streams from 0 to 6.6 ms (N = 128, captures before and after the fix: `evidence/nsys_streams_sync/sync_true_cuda_gpu_trace.csv` and `sync_false_cuda_gpu_trace.csv`).
:::

![Roofline, FP32, N = 128 [@williams2009roofline]; [@meres_orin]: `roofline_n128`.](../results/figures/roofline.png){width=62%}

| Kernel | AI [FLOP/B] | GB/s | % of the bandwidth roof |
|---|---:|---:|---:|
| `mean_kernel` | 0.25 | 31.1 | 30% |
| `detrend_window_kernel` | 0.25 | 54.5 | 53% |
| `power_kernel` | 0.25 | 49.5 | 48% |
| `average_kernel` | 0.25 | 85.5 | 84% |
| `prep_kernel` | 0.38 | 50.9 | 50% |
| `power_avg_kernel` | 0.50 | 94.1 | 92% |
| cuFFT | 6.24 | 97.5 | 95% |

Table: Position of the kernels on the roofline ([@meres_orin]: `roofline_n128`). All of them are below the ridge point (20.4 FLOP/byte), in the memory-bound region. `power_avg_kernel` and cuFFT run above 90% of the bandwidth roof; they can only be sped up by reducing the bytes moved. The `basic` kernels run at 30–84%; `mean_kernel` (one thread per segment, sequential loop) is the weakest, which is why I merged it into `prep_kernel`. `prep_kernel` runs at 50%; it reads the input twice (for the mean, then for the write). `segment_kernel` only copies, so it is not on the roofline. The cuFFT operation count is $5\,M \log_2 M$ (the complex scaling of benchFFT; for real input it is $2.5\,M \log_2 M$ [@fftw_speed], which gives AI ≈ 3.1), and the conclusion is the same.

| Threads/block | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|---:|---:|
| time [ms] | 1.457 | 1.466 | 1.424 | 1.415 | 1.424 | 1.500 |

Table: Time of `power_avg_kernel` as a function of block size (N = 128, mean of 10 runs; [@meres_orin]: `block_size_ms`). Between 128 and 512 the difference is below 1% (256 is the fastest, but only by 0.6%); with 32 and 64 threads it is 3–4% slower, with 1024 it is 6.0% slower. I chose 256: the difference between 128 and 512 is within measurement noise, and `prep_kernel` also uses this many threads for the reduction.

| Why `cupyx` is slow (N = 128) | |
|---|---|
| GPU time | 45.0 ms of the 53.7 ms |
| Passes | 10 full-size passes and cuFFT per call (mean twice, multiplication four times, copy twice, subtraction, conjugation); besides these, 10 tiny µs-scale kernels, 21 launches in total |
| FFT share | 6.1% |
| Allocation | not a cause: there is no `cudaMalloc`, CuPy serves from its pool |

Table: Nsight Systems, mean of 5 calls ([@meres_orin]: `cupyx_profile_n128`); total time: `times_ms`.

| nperseg | segments/row | scipy [ms] | `fused` [ms] | `graph` [ms] | error |
|---:|---:|---:|---:|---:|---:|
| 256 | 1023 | 672.9 | 26.5 | 19.2 | 1.8·10^−5^ |
| 512 | 511 | 715.0 | 21.8 | 14.5 | 4.7·10^−6^ |
| 1024 | 255 | 709.9 | 19.8 | 12.1 | 1.6·10^−6^ |
| 2048 | 127 | 713.7 | 18.8 | 11.4 | 7.2·10^−7^ |
| 4096 | 63 | 741.1 | 18.4 | 10.6 | 9.2·10^−7^ |

Table: Parameter: the effect of segment length, N = 128 ([@meres_orin]: `nperseg_n128`). With longer segments the GPU variants get faster (`graph` 19.2 → 10.6 ms), even though at 50% overlap the amount of data processed (K·M ≈ 2L) is nearly constant. Shorter segments mean more segments, and each gets its own block and reduction. The scipy time barely changes. The error (here for `fused`, on 128 rows) stays below the tolerance throughout and is largest for short segments.

::: note
**Spread of the measurements.** After many days of uptime, the times of the allocating variants fluctuated by 20–40% from run to run, and the ranking of the variants also swapped between the 5-run measurements (I did not keep these runs). First I took the median of 15 runs instead of 5, and measured after a reboot (the `compact_stall` counter in `/proc/vmstat` at 0) with `jetson_clocks`; this helped little. The measured time also included the per-call memory allocation. Two things showed this: the sum of the phase times fell short of the elapsed time (the phases of `fused` summed to 23 ms, its elapsed time was 34 ms; [@meres_elotte], In [13], In [19]), and the per-call `cudaMalloc` calls appeared in the Nsight API summary. An NVIDIA forum thread describes something similar: there, moving `cudaMalloc` out of the loop gave a 60% speedup (Kepler K10) [@nvidia_forum_malloc]. The fix is preallocation (`BufferPool`); the table below shows its effect. I did not record the spread after the fix either.
:::

| Variant | N = 128, before | after | ratio | N = 512, before | after | ratio |
|---|---:|---:|---:|---:|---:|---:|
| `basic` | 62.0 | 35.3 | 1.8× | 312.4 | 137.8 | 2.3× |
| `fused` | 34.4 | 19.9 | 1.7× | 285.5 | 73.2 | 3.9× |
| `pinned` | 35.0 | 13.2 | 2.7× | 241.5 | 48.4 | 5.0× |
| `streams` | 41.1 | 10.9 | 3.8× | 74.5 | 41.1 | 1.8× |
| `graph` | 12.2 | 12.1 | 1.0× | 47.7 | 47.4 | 1.0× |
| `managed` | 18.1 | 12.1 | 1.5× | 117.4 | 44.3 | 2.6× |

Table: Run time (ms) before and after replacing per-call memory allocation (`BufferPool`). Before: [@meres_elotte], In [19]; after: [@meres_orin]: `times_ms`. `graph` already preallocated, so its time did not change.

::: note
**Allocation synchronizes.** Before `BufferPool`, every call allocated its buffers with `cudaMalloc`. Device memory allocation is an implicit synchronization point: operations in different streams issued before and after the allocation cannot run in parallel [@cuda_guide], and the allocation itself can be slow [@nvidia_forum_malloc]. So the measured elapsed time included both the allocation and the waiting. Now the warm-up call allocates the buffers and the measured calls reuse them.
:::

## 7. Summary

The measurements support the claim made in class that an algorithm tailored to a given task can beat a general-purpose library function. My best GPU variant is faster than `cupyx.scipy.signal.welch` at every measured N: about 4 times at N = 1 (`graph`, 0.5 ms against 1.9 ms), 5.3 times at N = 512 (`streams`, 41.1 ms against 218.4 ms), and from N ≥ 16 even the simplest variant, `basic`, is faster than it ([@meres_orin]: `times_ms`). Accuracy stayed below the tolerance meanwhile: the difference of my variants from scipy is 7.5·10^−7^, that of cupyx is 3.9·10^−7^ (Section 5).

Of the techniques, kernel fusion (time of my kernels 23.3 → 8.0 ms) and pinned memory (copy 9.3 → 2.8 ms) gave the most; at N ≤ 16 the CUDA Graph wins, at N ≥ 128 the overlap of streams. I measured on one machine only, on an integrated GPU and for one configuration, and I did not record the spread.

The reason for the difference is how many times the data passes through memory. Both solutions call the same cuFFT, but cupyx is general: it handles any window, detrend, axis and scaling, so it performs the steps as general element-wise CuPy operations run one after another [@cupyx_welch; @cupyx_src]. Each call runs 10 such full-size passes, and the FFT is only 6.1% of the GPU time (Section 6). My code was written for a single configuration, so it does the slicing, the mean and the window in one kernel, and the squaring and the averaging in another. The task is memory-bound (Section 6, roofline), so the number of passes over memory determines the run time.

::: note
**The cupyx steps in the source.** `welch` calls `_spectral_helper` and `_fft_helper` through `csd` [@cupyx_src]. The steps in order, without the parameter handling and the tiny operations; the comments count the full passes over memory (Nsight, [@meres_orin]: `cupyx_profile_n128`):

```python
result = detrend_func(result)           # mean, subtraction: 2 passes
result = win * result                   # window (complex64!): 1 pass
result = result.real                    # view; copied before the FFT: 1 pass
result = cupy.fft.rfft(result, n=nfft)  # cuFFT
result = cupy.conj(result) * result     # |X|²: 2 passes
result *= scale                         # scaling: 1 pass
result[..., 1:-1] *= 2                  # one-sided spectrum: 1 pass
result = result.astype(outdtype)        # copy: 1 pass
Pxy = Pxy.mean(axis=-1)                 # mean over segments: 1 pass
```

cupyx converts the window to the output type, complex64, so windowing writes twice as many bytes as the real data would need, and a copy is needed afterwards. My code does the same in two kernels and cuFFT (`prep_kernel`, `power_avg_kernel`).
:::

## References {- .refs}

::: {#refs}
:::
