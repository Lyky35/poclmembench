#ifndef VULKANBACKEND_H_
#define VULKANBACKEND_H_
#include <vector>
#include "BenchBackend.hpp"

/**
 * Vulkan memory benchmark backend.
 *
 * Talks to the Vulkan loader which is loaded dynamically at runtime
 * (vulkan-1.dll on Windows, libvulkan.so.1 on POSIX), so the binary has no
 * link time dependency on the Vulkan SDK or any vendor driver. The fill
 * kernel is embedded as SPIR-V (see src/VulkanKernelSPIRV.hpp) and compiled
 * by the driver when the shader module is created.
 */
namespace vulkanBackend {

/** the backend is always compiled in (dynamic loading), so true */
bool compiledIn();

/** true when the Vulkan loader loads and at least one device is present */
bool available();

/** all Vulkan physical devices, empty when unavailable */
std::vector<BackendDeviceInfo> enumerate();

/**
 * Run the fill benchmark on one Vulkan device, mirroring cudaBackend::run:
 * every chunk buffer is allocated right before the chunk is benchmarked,
 * so the device memory grows chunk by chunk instead of being committed all
 * at once up front; every chunk is warmed up, timed with timestamp queries
 * (host clock as fallback), read back and checked with a CRC and an
 * artifact scan.
 * @param device index into enumerate()
 * @param chunkMB chunk size in MB
 * @param repeats number of timed kernel dispatches per chunk
 * @param out progress output, same format as the console tool
 * @param observer optional per chunk callback for the GUI grid
 * @param maxChunks stop after this many chunks, 0 = use all device memory
 *        (the automated test passes a small value, software devices report
 *        the whole system RAM as device local memory)
 * @param parallel 1 = sequential chunks, >1 = spread the chunks over
 *        that many worker threads (one chunk per CPU core in the GUI)
 * @param stress stress test mode: instead of a finite benchmark, fill +
 *        readback + CRC passes cycle continuously over all chunks until
 *        the observer requests a stop, the load a memory stresser applies
 *        (like memtest_vulkan). Per chunk lines are only printed on
 *        failure, a summary line marks every completed pass. Chunk buffers
 *        allocated in the first pass are cached and re-used afterwards.
 * @return 0 when all chunks passed, 1 when FAILED was reported,
 *         2 when the chunk observer requested a stop
 */
int run(int device, int chunkMB, int repeats, std::ostream &out,
		const ChunkObserver &observer, int maxChunks = 0, int parallel = 1,
		int stress = 0);

}

#endif /* VULKANBACKEND_H_ */