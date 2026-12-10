#ifndef BENCHBACKEND_H_
#define BENCHBACKEND_H_
#include <functional>
#include <ostream>
#include <string>
#include <vector>

#include "OclEngine.hpp" /** ChunkResult, ChunkPhase */

/**
 * Benchmark backends selectable in the WinGUI.
 * OpenCL works on every GPU, CUDA only on NVIDIA, ROCm only on AMD,
 * Vulkan on every Vulkan capable device.
 */
enum BackendKind {
	BACKEND_OPENCL = 0,
	BACKEND_CUDA = 1,
	BACKEND_ROCM = 2,
	BACKEND_VULKAN = 3
};

/** one benchmark capable device as seen by a backend */
struct BackendDeviceInfo {
	std::string name;
	std::string vendor;
	unsigned long long globalMem; /** bytes */
	bool isGpu;
	BackendKind kind;
};

/** callback for per chunk progress/result reporting, see ChunkResult */
typedef std::function<void(const ChunkResult &)> ChunkObserver;

#endif /* BENCHBACKEND_H_ */