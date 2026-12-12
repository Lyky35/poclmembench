#ifndef OCLENGINE_H_
#define OCLENGINE_H_
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_MINIMUM_OPENCL_VERSION 120
#include <functional>
#include <iostream>
#include <ostream>
#include <string>
#include <vector>
#include "cl2.hpp"

/** when a chunk report was produced */
enum ChunkPhase {
	CHUNK_STARTED = 0, /** benchmarking of the chunk begins */
	CHUNK_DONE = 1     /** chunk verified, all result fields are final */
};

/**
 * Verification result of a single benchmark chunk, reported to the observer
 * callback after the chunk was written, timed, read back and checked.
 */
struct ChunkResult {
	int index;          /** chunk number, 0-based */
	size_t startMB;     /** start offset of the chunk inside the benchmarked memory */
	size_t endMB;       /** end offset of the chunk */
	double speedGbs;    /** average write speed in GByte/s, 0 when not measurable */
	bool ok;            /** true when crc/error/artifact checks all passed */
	uint32_t crc;       /** crc-32 of the read back content */
	uint32_t expectedCrc; /** expected crc-32 of a clean chunk */
	size_t artifacts;   /** number of words not holding the fill value */
	size_t firstBadWord; /** index of the first artifact word */
	std::string error;  /** OpenCL error description, empty when no error */
	ChunkPhase phase;   /** CHUNK_STARTED or CHUNK_DONE */

	ChunkResult() :
			index(0), startMB(0), endMB(0), speedGbs(0), ok(false), crc(0),
			expectedCrc(0), artifacts(0), firstBadWord(0), phase(CHUNK_DONE) {
	}
};

/** one OpenCL device as reported by enumeratePlatforms() */
struct DeviceEntry {
	std::string name;
	std::string vendor;
	cl_ulong globalMem;
	cl_ulong maxAllocMem;
	cl_uint type;       /** CL_DEVICE_TYPE_* */
	bool available;
};

/** one OpenCL platform with its devices as reported by enumeratePlatforms() */
struct PlatformEntry {
	std::string name;
	std::string vendor;
	std::string version;
	std::vector<DeviceEntry> devices;
};

class OclEngine {
	cl::Platform platform;
	cl::Device device;
	cl::Context context;
	std::vector<cl::Buffer> buffers;
	/** size of the uneven final buffer when the budget remainder was
	 * allocated as a smaller last chunk, 0 when all chunks are equal */
	size_t partialBufSize = 0;
	bool checksFailed;
	size_t allocErrors;
	std::ostream &out;
	std::function<bool(const ChunkResult &)> chunkObserver;

public:
	/**
	 * Default constructor
	 */
	OclEngine();
	/**
	 * @param platform platform index (0 based), -1 for the first one
	 * @param device device index inside the platform (0 based), -1 for the first one
	 * @param output where the engine reports its progress, std::cout by default
	 */
	OclEngine(const int platform, const int device, std::ostream &output = std::cout);

	/**
	 * Select chosen platform and device
	 * @param platform - this is platform (-1) means get default
	 * @param device - this is device (-1) means get default (GPU)
	 * @return
	 */
	bool select(const int platform, const int device);

	/**
	 * get readable info about detected platforms an devices
	 * @return string containing gathered info
	 */
	void clinfo(std::ostream &os);

	/**
	 * Enumerate all OpenCL platforms with their devices, for GUI dropdowns.
	 * @return one entry per platform, empty when no OpenCL is installed
	 */
	static std::vector<PlatformEntry> enumeratePlatforms();

	/**
	 * @return name of the selected device
	 */
	std::string deviceName() const;

	/**
	 * @return total global memory of the selected device in bytes
	 */
	cl_ulong globalMemory() const;

	/**
	 * Number of chunks that would be allocated for the given chunk size,
	 * using the same formula as AllocBuffers(), without allocating anything.
	 * @param chunkSize chunk size in MB
	 */
	size_t plannedChunkCount(int chunkSize) const;

	/**
	 * Register a callback that is invoked after every verified chunk.
	 * Used by GUI frontends to update progress visualisations.
	 */
	void setChunkObserver(std::function<bool(const ChunkResult &)> observer) {
		chunkObserver = observer;
	}

	cl::Program CreateProgram();

	/**
	 * Run the memory benchmark. Every chunk is verified afterwards with a
	 * CRC check, an OpenCL error check and an artifact scan of the content.
	 * @param function kernel to run
	 * @param size chunk size in MB
	 * @param repeats number of timed kernel runs per chunk
	 * @param parallel 1 = sequential chunks, >1 = spread the chunks over
	 *        that many worker threads (one chunk per CPU core in the GUI)
	 * @param stress stress test mode: instead of a finite benchmark, fill +
	 *        readback + CRC passes cycle continuously over all chunks until
	 *        the observer requests a stop, the load a memory stresser applies
	 *        (like memtest_vulkan). Per chunk lines are only printed on
	 *        failure, a summary line marks every completed pass.
	 * @return 0 when all chunks passed, 1 when FAILED was reported,
	 *         2 when the chunk observer requested a stop
	 */
	int RunBench1(const std::string &function, int size, const int repeats,
		const int parallel = 1, const int stress = 0);

	/**
	 * @return true when the last run finished without crc/error/artifact failures
	 */
	bool allChecksPassed() const {
		return !checksFailed;
	}

	size_t AllocBuffers(const int chunkSize);

	/**
	 * Destructor
	 */
	virtual ~OclEngine();
};

#endif /* OCLENGINE_H_ */