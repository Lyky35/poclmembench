#ifndef ROCMBACKEND_H_
#define ROCMBACKEND_H_
#include <ostream>
#include <vector>
#include "BenchBackend.hpp"

/**
 * ROCm (AMD GPU) memory benchmark backend.
 *
 * Implemented on top of the HIP runtime API. HIP is only available with the
 * ROCm/HIP SDK installed, so this backend is compiled in only when the build
 * is configured with -DPOCLENGBENCH_ENABLE_ROCM=ON (and hipcc as compiler).
 * Without that, all functions report "not available" and the GUI disables
 * the ROCm option.
 */
namespace rocmBackend {

/** true when the backend was compiled in (HIP SDK present at build time) */
bool compiledIn();

/** true when the HIP runtime is usable and at least one AMD GPU is present */
bool available();

/** all ROCm devices, empty when unavailable */
std::vector<BackendDeviceInfo> enumerate();

/**
 * Run the fill benchmark on one ROCm device, same semantics as
 * cudaBackend::run() / OclEngine::RunBench1().
 * @return 0 when all chunks passed, 1 when FAILED was reported
 */
int run(int device, int chunkMB, int repeats, std::ostream &out,
		const ChunkObserver &observer);

}

#endif /* ROCMBACKEND_H_ */