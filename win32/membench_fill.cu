// ---------------------------------------------------------------------------
// poclmembench WinGUI - CUDA fill kernel for the memory benchmark.
//
// Compiled to PTX text (win32/membench_fill.ptx) which is embedded into
// src/CudaKernelPTX.hpp and JIT-compiled by the NVIDIA driver at runtime,
// so the GUI needs no CUDA toolkit or import libraries at link time.
//
// Regenerate with:
//   nvcc -ptx -arch=compute_75 -O2 membench_fill.cu -o membench_fill_compute_75.ptx
//
// Note: the fill vector is written explicitly with make_int4(). A bare
// (int4)125 cast does NOT broadcast on CUDA - nvcc lowers it to {125,0,0,0},
// which would not match the host reference (every 32 bit word = 125, the same
// content the OpenCL and Vulkan kernels produce). make_int4() guarantees all
// four components are 125.
// ---------------------------------------------------------------------------
extern "C" __global__ void membench_fill(int4 *dst, int n) {
	int no = blockIdx.x * blockDim.x + threadIdx.x;
	if (no < n)
		dst[no] = make_int4(125, 125, 125, 125);
}