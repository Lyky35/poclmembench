#ifndef ROCMBACKEND_H_
#define ROCMBACKEND_H_
#include <ostream>
#include <vector>
#include "BenchBackend.hpp"

/**
 * ROCm (AMD GPU) memory benchmark backend.
 *
 * Implemented on top of the HIP runtime API, which is loaded dynamically at
 * runtime (amdhip64.dll on Windows, libamdhip64.so on Linux): no HIP SDK and
 * no hipcc needed to build poclmembench. On systems without the AMD ROCm
 * runtime the backend reports "not available" and the GUI disables the ROCm
 * option.
 */
namespace rocmBackend {

/** true when the backend is usable at all (always true: the runtime is
 * loaded dynamically) */
bool compiledIn();

/** true when the HIP runtime is usable and at least one AMD GPU is present */
bool available();

/** all ROCm devices, empty when unavailable */
std::vector<BackendDeviceInfo> enumerate();

/** HIP runtime version as "X.Y.Z" (e.g. "6.2.4"), empty when the runtime
 * is not usable or does not report a version. The GUI shows it next to
 * the platform selector. */
std::string versionString();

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
 * @param stress stress test mode: instead of a finite benchmark, fill +
 *        readback + CRC passes cycle continuously over all chunks until
 *        the observer requests a stop, the load a memory stresser applies
 *        (like memtest_vulkan). Per chunk lines are only printed on
 *        failure, a summary line marks every completed pass. Allocated
 *        chunks are cached and re-used by the later passes.
 * @return 0 when all chunks passed, 1 when FAILED was reported,
 *         2 when the chunk observer requested a stop
 */
int run(int device, int chunkMB, int repeats, std::ostream &out,
		const ChunkObserver &observer, int maxChunks = 0,
		int parallel = 1, int stress = 0);

}

#endif /* ROCMBACKEND_H_ */