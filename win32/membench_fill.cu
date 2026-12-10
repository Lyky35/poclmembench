// ---------------------------------------------------------------------------
// poclmembench WinGUI - CUDA fill kernel for the memory benchmark.
//
// Compiled to PTX text (win32/membench_fill.ptx) which is embedded into
// src/CudaKernelPTX.hpp and JIT-compiled by the NVIDIA driver at runtime,
// so the GUI needs no CUDA toolkit or import libraries at link time.
//
// Regenerate with:
//   nvcc -ptx -arch=compute_50 -O2 membench_fill.cu -o membench_fill.ptx
// ---------------------------------------------------------------------------
extern "C" __global__ void membench_fill(int4 *dst, int n) {
	int no = blockIdx.x * blockDim.x + threadIdx.x;
	if (no < n)
		dst[no] = (int4) 125;
}