#ifndef CUDABACKEND_H_
#define CUDABACKEND_H_
#include <vector>
#include "BenchBackend.hpp"

/**
 * CUDA memory benchmark backend.
 *
 * Uses the CUDA driver API which is loaded dynamically from nvcuda.dll at
 * runtime, so the binary has no link time dependency on any CUDA toolkit.
 * The fill kernel is embedded as PTX text (see src/CudaKernelPTX.hpp) and
 * JIT compiled by the driver. Four PTX variants are tried in order, from
 * ISA 6.4/sm_50 (drivers r418+, CUDA 10.1+, Maxwell+) down to
 * ISA 3.1/sm_30 (drivers r302+, CUDA 5.0+, Kepler+), so the backend runs
 * on NVIDIA hardware from 2013 to the present; the rung that loaded is
 * named in the log, and unusual cards (e.g. the CMP 170HX on patched data
 * center drivers) are identified by name, compute capability and driver
 * version.
 */
namespace cudaBackend {

/** the CUDA backend is always compiled in (dynamic loading), so true */
bool compiledIn();

/** true when nvcuda.dll loads and at least one CUDA device is present */
bool available();

/** why available() is false, for the log; empty when it is true */
std::string unavailableReason();

/** all CUDA devices, empty when unavailable */
std::vector<BackendDeviceInfo> enumerate();

/** CUDA driver version as the driver API reports it (e.g. 12060 for
 * CUDA 12.6), 0 when the driver is not usable. The GUI shows it next to
 * the platform selector. */
int driverVersion();

/**
 * Run the fill benchmark on one CUDA device, mirroring OclEngine::RunBench1:
 * chunks are allocated until the device memory is used up, every chunk is
 * warmed up, timed with CUDA events, read back and checked with a CRC and an
 * artifact scan.
 * @param device index into enumerate()
 * @param chunkMB chunk size in MB
 * @param repeats number of timed kernel launches per chunk
 * @param out progress output, same format as the console tool
 * @param observer optional per chunk callback for the GUI grid
 * @param parallel 1 = sequential chunks, >1 = spread the chunks over
 *        that many worker threads (one chunk per CPU core in the GUI)
 * @param ptxRung PTX era selection of the GUI: 0 = auto, try all ladder
 *        rungs newest first; 1 = CUDA 10.1+ only (PTX ISA 6.4 rungs);
 *        2 = CUDA 6.0-10.0 (PTX ISA 4.0 rung); 3 = CUDA 5.0-5.5
 *        (PTX ISA 3.1 rung). Values outside 0..3 behave like 0.
 * @param stress stress test mode: instead of a finite benchmark, fill +
 *        readback + CRC passes cycle continuously over all chunks until
 *        the observer requests a stop, the load a memory stresser applies
 *        (like memtest_vulkan). Per chunk lines are only printed on
 *        failure, a summary line marks every completed pass.
 * @return 0 when all chunks passed, 1 when FAILED was reported,
 *         2 when the chunk observer requested a stop
 */
int run(int device, int chunkMB, int repeats, std::ostream &out,
		const ChunkObserver &observer, int parallel = 1, int ptxRung = 0,
		int stress = 0);

}

#endif /* CUDABACKEND_H_ */