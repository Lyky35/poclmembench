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
	/** bytes the device reports free right now (desktop and driver usage
	 * excluded), 0 when the backend cannot query it - the GUI chunk map
	 * then plans over the total, like those backends do */
	unsigned long long freeMem = 0;
	bool isGpu;
	BackendKind kind;
};

/**
 * Callback for per chunk progress/result reporting, see ChunkResult.
 * Return false from the callback to request a stop: the backend finishes
 * the current chunk, stops before benchmarking the next one and reports
 * "STOPPED". The GUI uses this for its Stop button; callbacks that do not
 * care simply return true.
 */
typedef std::function<bool(const ChunkResult &)> ChunkObserver;

#endif /* BENCHBACKEND_H_ */