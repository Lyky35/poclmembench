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
 * @param device index into enumerate()
 * @param chunkMB chunk size in MB
 * @param repeats number of timed kernel dispatches per chunk
 * @param out progress output, same format as the console tool
 * @param observer optional per chunk callback for the GUI grid
 * @param maxChunks stop after this many chunks, 0 = use all device memory
 *        (the automated test passes a small value so it stays quick even on
 *        GPUs with a lot of VRAM)
 * @param parallel 1 = sequential chunks, >1 = spread the chunks over
 *        that many worker threads (one chunk per CPU core in the GUI)
 * @return 0 when all chunks passed, 1 when FAILED was reported,
 *         2 when the chunk observer requested a stop
 */
int run(int device, int chunkMB, int repeats, std::ostream &out,
		const ChunkObserver &observer, int maxChunks = 0,
		int parallel = 1);

}

#endif /* ROCMBACKEND_H_ */