
import warnings
from numba import cuda, float32, config
from numba.cuda.cudadrv.devicearray import DeviceNDArray
from numba.cuda.cudadrv.driver import Stream
from scipy import signal
import numpy as np
import cupy as cp

# Pipelining concept:
# stream 1: [MEMCPY H2D] [prep | FFT | power_avg] [MEMCPY D2H]
# stream 2:      [MEMCPY H2D] [prep | FFT | power_avg] [MEMCPY D2H]
# stream 3:           [MEMCPY H2D] [prep | FFT | power_avg] [MEMCPY D2H]


@cuda.jit
def prep_kernel(x, w, segs, nseg, step):
    r = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    n = r // nseg

    start = (r % nseg) * step
    nperseg = segs.shape[1]
    s_sum = cuda.shared.array(0, dtype=float32)
    acc = float32(0)
    j = tid
    while j < nperseg:
        acc += x[n, start + j]
        j += cuda.blockDim.x
    s_sum[tid] = acc
    cuda.syncthreads()
    stride = cuda.blockDim.x // 2
    while stride > 0:
        if tid < stride:
            s_sum[tid] += s_sum[tid + stride]
        stride //= 2
        cuda.syncthreads()
    mean = s_sum[0] / float32(nperseg)
    j = tid
    while j < nperseg:
        segs[r, j] = (x[n, start + j] - mean) * w[j]
        j += cuda.blockDim.x


@cuda.jit
def power_avg_kernel(spec, out, nseg, scale):
    idx = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x
    nfreq = out.shape[1]
    if idx < out.shape[0] * nfreq:
        n = idx // nfreq
        f = idx % nfreq
        acc = float32(0)
        for k in range(nseg):
            c = spec[n * nseg + k, f]
            acc += c.real * c.real + c.imag * c.imag
        val = acc * scale / float32(nseg)
        if f > 0 and f < nfreq - 1:
            val *= 2
        out[n, f] = val


def cupy_stream(s: Stream) -> cp.cuda.ExternalStream:
    ptr = int(s.handle.value) if hasattr(s.handle, "value") else int(s.handle)
    return cp.cuda.ExternalStream(ptr)


def stream_test() -> None:
    # params
    fs, L, nperseg, N = 1 / 60, 131072, 1024, 128
    n_stream, n_chunk, block, block_reduce = 3, 4, 256, 256
    shared_bytes = block_reduce * 4
    step = nperseg // 2
    nseg = (L - nperseg) // step + 1
    nfreq = nperseg // 2 + 1
    window = signal.get_window("hann", nperseg).astype(np.float32)
    scale = np.float32(1.0 / (fs * np.sum(window**2)))

    # host data
    hp_x = cuda.pinned_array((N, L), dtype=np.float32)
    hp_x[:] = np.random.default_rng(0).normal(0, 1, (N, L))
    hp_out = cuda.pinned_array((N, nfreq), dtype=np.float32)
    hp_x_slices = np.array_split(hp_x, n_chunk)
    hp_out_slices = np.array_split(hp_out, n_chunk)
    rows = hp_x_slices[0].shape[0]
    d_w = cuda.to_device(window)

    # create the streams and the device buffers
    streams: list[Stream] = []
    d_bufs: list[tuple[DeviceNDArray, DeviceNDArray, DeviceNDArray]] = []
    for i in range(n_stream):
        streams.append(cuda.stream())
        d_bufs.append(
            (
                cuda.device_array((rows, L), dtype=np.float32),
                cuda.device_array((rows * nseg, nperseg), dtype=np.float32),
                cuda.device_array((rows, nfreq), dtype=np.float32),
            )
        )

    # start copy and calc; round 0 is the warm-up (JIT compile, cuFFT plan, CuPy memory pool),
    # only rounds 1-3 are recorded (nsys --capture-range=cudaProfilerApi)
    for it in range(4):
        if it == 1:
            cp.cuda.runtime.profilerStart()
        for i in range(n_chunk):
            s = streams[i % n_stream]
            d_x, d_segs, d_out = d_bufs[i % n_stream]
            m = hp_x_slices[i].shape[0]
            s.synchronize()
            cuda.to_device(hp_x_slices[i], to=d_x[:m], stream=s)
            prep_kernel[m * nseg, block_reduce, s, shared_bytes](
                d_x, d_w, d_segs, nseg, step
            )
            with cupy_stream(s):
                d_spec = cp.fft.rfft(cp.asarray(d_segs[: m * nseg]), axis=-1)
            grid = int(np.ceil(m * nfreq / block))
            power_avg_kernel[grid, block, s](
                cuda.as_cuda_array(d_spec, sync=False), d_out[:m], nseg, scale
            )
            d_out[:m].copy_to_host(hp_out_slices[i], stream=s)
        cuda.synchronize()
    cp.cuda.runtime.profilerStop()
    print(f"Kernel result: {hp_out.shape}")


def main() -> None:
    stream_test()


if __name__ == "__main__":
    main()
