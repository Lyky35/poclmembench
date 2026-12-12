// ---------------------------------------------------------------------------
// poclmembench WinGUI - ROCm (AMD GPU) memory benchmark backend
//
// Talks to the HIP runtime through amdhip64.dll (Windows) / libamdhip64.so
// (Linux), loaded dynamically at runtime, so no HIP SDK and no hipcc are
// needed to build poclmembench: any system with the AMD ROCm runtime
// installed shows the ROCm option as available. The HIP runtime API is a C
// API, every entry point is resolved with GetProcAddress/dlsym.
//
// The canonical fill is every 32 bit word = 125, i.e. the bytes 7D 00 00
// 00 in memory. hipMemsetD32 writes that word value in one device side
// pass at full memory speed, so no kernel source is needed. (hipMemset
// writes one byte value everywhere - that would give the words
// 0x7D7D7D7D, not 125 - and a pitched width-1 2D memset is
// pathologically slow on real hardware.) If the runtime does not export
// hipMemsetD32, a host pattern buffer is copied over the chunk instead.
// The content matches the OpenCL/CUDA/Vulkan kernels, so the host
// reference CRC is the same.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <ostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "RocmBackend.hpp"
#include "Crc32.hpp"
#include "VramPolicy.hpp"
#include "FailCluster.hpp"

namespace {

// ------------------------------------------------------- HIP runtime types
typedef int hipError_t;
/**
 * Device name and memory size come from hipDeviceGetName() and
 * hipMemGetInfo(), not from hipGetDeviceProperties(): hipDeviceProp_t
 * changed its field order between HIP versions (HIP 6 inserted uuid/luid
 * fields before totalGlobalMem), so reading the struct through a fixed
 * layout would pick up the wrong bytes on newer runtimes. The two APIs
 * below are plain C with a stable signature.
 */
typedef hipError_t (*PFN_hipInit)(unsigned);
typedef hipError_t (*PFN_hipGetDeviceCount)(int *);
typedef hipError_t (*PFN_hipDeviceGetName)(char *, int, int);
typedef hipError_t (*PFN_hipMemGetInfo)(size_t *, size_t *);
typedef hipError_t (*PFN_hipSetDevice)(int);
typedef hipError_t (*PFN_hipMalloc)(void **, size_t);
typedef hipError_t (*PFN_hipFree)(void *);
typedef hipError_t (*PFN_hipMemcpy)(void *, const void *, size_t, int);
typedef hipError_t (*PFN_hipMemsetD32)(void *, int, size_t);
typedef hipError_t (*PFN_hipStreamCreate)(void **);
typedef hipError_t (*PFN_hipStreamDestroy)(void *);
typedef hipError_t (*PFN_hipEventCreate)(void **);
typedef hipError_t (*PFN_hipEventRecord)(void *, void *);
typedef hipError_t (*PFN_hipEventSynchronize)(void *);
typedef hipError_t (*PFN_hipEventElapsedTime)(float *, void *, void *);
typedef hipError_t (*PFN_hipEventDestroy)(void *);
typedef const char * (*PFN_hipGetErrorString)(hipError_t);

/** hipPointerGetAttribute reads the attributes of an allocated pointer.
 * The hipPointer_attribute enum is explicitly numbered since HIP
 * introduced the API (hip_runtime_api.h): RANGE_START_ADDR = 11,
 * RANGE_SIZE = 12. Optional: runtimes without the export skip the
 * address ranges and the VRAM diagnostics cluster by MB offsets. */
const int HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR = 11;
const int HIP_POINTER_ATTRIBUTE_RANGE_SIZE = 12;
typedef hipError_t (*PFN_hipPointerGetAttribute)(void *, int, void *);

/** hipRuntimeGetVersion reports the HIP runtime version as
 * MAJOR*10000000 + MINOR*100000 + PATCH (hip_runtime_api.h); optional,
 * old runtimes without the export simply show no version */
typedef hipError_t (*PFN_hipRuntimeGetVersion)(int *);

/** hipMemcpyKind values for the host/device copies */
const int HIP_MEMCPY_HTOH = 1;
const int HIP_MEMCPY_DTOH = 2;

/** all runtime entry points used by the backend */
struct HipApi {
#ifdef _WIN32
	HMODULE lib;
#else
	void *lib;
#endif
	PFN_hipInit hipInit;
	PFN_hipGetDeviceCount hipGetDeviceCount;
	PFN_hipDeviceGetName hipDeviceGetName;
	PFN_hipMemGetInfo hipMemGetInfo;
	PFN_hipSetDevice hipSetDevice;
	PFN_hipMalloc hipMalloc;
	PFN_hipFree hipFree;
	PFN_hipMemcpy hipMemcpy;
	PFN_hipMemsetD32 hipMemsetD32;
	PFN_hipStreamCreate hipStreamCreate;
	PFN_hipStreamDestroy hipStreamDestroy;
	PFN_hipEventCreate hipEventCreate;
	PFN_hipEventRecord hipEventRecord;
	PFN_hipEventSynchronize hipEventSynchronize;
	PFN_hipEventElapsedTime hipEventElapsedTime;
	PFN_hipEventDestroy hipEventDestroy;
	PFN_hipGetErrorString hipGetErrorString;
	/** optional: allocation address ranges for the VRAM diagnostics */
	PFN_hipPointerGetAttribute hipPointerGetAttribute;
	/** optional: runtime version for the platform selector */
	PFN_hipRuntimeGetVersion hipRuntimeGetVersion;

	HipApi() :
#ifdef _WIN32
			lib(NULL),
#else
			lib(NULL),
#endif
			hipInit(NULL), hipGetDeviceCount(NULL), hipDeviceGetName(NULL),
			hipMemGetInfo(NULL),
			hipSetDevice(NULL), hipMalloc(NULL), hipFree(NULL), hipMemcpy(NULL),
			hipMemsetD32(NULL), hipStreamCreate(NULL),
			hipStreamDestroy(NULL),
			hipEventCreate(NULL), hipEventRecord(NULL), hipEventSynchronize(NULL),
			hipEventElapsedTime(NULL), hipEventDestroy(NULL),
			hipGetErrorString(NULL), hipPointerGetAttribute(NULL),
			hipRuntimeGetVersion(NULL) {
	}

	void *symbol(const char *name) const {
#ifdef _WIN32
		return (void *) GetProcAddress(lib, name);
#else
		return dlsym(lib, name);
#endif
	}

	bool load() {
		if (lib)
			return true;
		static const char *libs[] = {
#ifdef _WIN32
				"hip.dll", "amdhip64.dll"
#else
				"libamdhip64.so"
#endif
		};
		for (size_t i = 0; i < sizeof(libs) / sizeof(libs[0]) && !lib; i++) {
#ifdef _WIN32
			lib = LoadLibraryA(libs[i]);
#else
			lib = dlopen(libs[i], RTLD_LAZY);
#endif
		}
		if (!lib)
			return false;
hipInit = (PFN_hipInit) symbol("hipInit");
		hipGetDeviceCount = (PFN_hipGetDeviceCount) symbol("hipGetDeviceCount");
		hipDeviceGetName = (PFN_hipDeviceGetName) symbol("hipDeviceGetName");
		hipMemGetInfo = (PFN_hipMemGetInfo) symbol("hipMemGetInfo");
		hipSetDevice = (PFN_hipSetDevice) symbol("hipSetDevice");
		hipMalloc = (PFN_hipMalloc) symbol("hipMalloc");
		hipFree = (PFN_hipFree) symbol("hipFree");
		hipMemcpy = (PFN_hipMemcpy) symbol("hipMemcpy");
		hipMemsetD32 = (PFN_hipMemsetD32) symbol("hipMemsetD32");
		hipStreamCreate = (PFN_hipStreamCreate) symbol("hipStreamCreate");
		hipStreamDestroy = (PFN_hipStreamDestroy) symbol("hipStreamDestroy");
		hipEventCreate = (PFN_hipEventCreate) symbol("hipEventCreate");
		hipEventRecord = (PFN_hipEventRecord) symbol("hipEventRecord");
		hipEventSynchronize = (PFN_hipEventSynchronize)
				symbol("hipEventSynchronize");
		hipEventElapsedTime = (PFN_hipEventElapsedTime)
				symbol("hipEventElapsedTime");
		hipEventDestroy = (PFN_hipEventDestroy) symbol("hipEventDestroy");
		hipGetErrorString = (PFN_hipGetErrorString) symbol("hipGetErrorString");
		// optional: VRAM diagnostics - allocation address ranges
		hipPointerGetAttribute = (PFN_hipPointerGetAttribute) symbol(
				"hipPointerGetAttribute");
		// optional: runtime version for the platform selector
		hipRuntimeGetVersion = (PFN_hipRuntimeGetVersion) symbol(
				"hipRuntimeGetVersion");
#undef HIP_GET
		if (!hipGetDeviceCount || !hipDeviceGetName || !hipMemGetInfo
				|| !hipMalloc
				|| !hipFree || !hipMemcpy)
			return false;
		return true;
	}
};

HipApi g_hip;

/** canonical fill: every 32 bit word = 125 (bytes 7D 00 00 00 in
 * memory), written in one pass by hipMemsetD32 */
const int FILL_VALUE = 125;

std::string toHex(uint32_t value) {
	std::ostringstream os;
	os << "0x" << std::hex << std::setw(8) << std::setfill('0') << value;
	return os.str();
}

std::string hipError(hipError_t r) {
	if (!g_hip.hipGetErrorString)
		return std::string();
	const char *s = g_hip.hipGetErrorString(r);
	return s ? std::string(s) : std::string();
}

}

// ---------------------------------------------------------------------------
namespace rocmBackend {

bool compiledIn() {
	return true; // the runtime is loaded dynamically, always compiled in
}

bool available() {
	if (!g_hip.load())
		return false;
	int count = 0;
	if (g_hip.hipGetDeviceCount(&count) != 0)
		return false;
	return count > 0;
}

std::vector<BackendDeviceInfo> enumerate() {
	std::vector<BackendDeviceInfo> list;
	if (!available())
		return list;
	int count = 0;
	g_hip.hipGetDeviceCount(&count);
	for (int i = 0; i < count; i++) {
		char name[256];
		name[0] = 0;
		g_hip.hipDeviceGetName(name, (int) sizeof(name), i);
		// hipMemGetInfo reports on the current device, select it first
		g_hip.hipSetDevice(i);
		size_t freeBytes = 0, totalBytes = 0;
		g_hip.hipMemGetInfo(&freeBytes, &totalBytes);
		BackendDeviceInfo info;
		info.name = name;
		info.vendor = "AMD";
		info.globalMem = (unsigned long long) totalBytes;
		/** the free part (desktop and driver usage excluded) is what the
		 * run budgets over; the GUI chunk map plans from it too */
		info.freeMem = (unsigned long long) freeBytes;
		info.isGpu = true;
		info.kind = BACKEND_ROCM;
		list.push_back(info);
	}
	/** leave the runtime on device 0, enumerate() must not change state */
	g_hip.hipSetDevice(0);
	return list;
}

std::string versionString() {
	if (!g_hip.load())
		return std::string();
	int version = 0;
	if (!g_hip.hipRuntimeGetVersion || g_hip.hipRuntimeGetVersion(&version)
			!= 0 || version <= 0)
		return std::string();
	/** MAJOR*10000000 + MINOR*100000 + PATCH (hip_runtime_api.h) */
	char buf[32];
	snprintf(buf, sizeof(buf), "%d.%d.%d", version / 10000000,
			(version / 100000) % 100, version % 100000);
	return std::string(buf);
}

int run(int device, int chunkMB, int repeats, std::ostream &out,
		const ChunkObserver &observer, int maxChunks, int parallel,
		int stress) {
	if (chunkMB <= 0 || repeats <= 0) {
		out << "FAILED (invalid chunk size or repeats)" << std::endl;
		return 1;
	}
	if (!g_hip.load()) {
		out << "FAILED (ROCm runtime not found: hip.dll/amdhip64.dll (Windows)"
				" or libamdhip64.so (Linux); install the AMD ROCm runtime)"
				<< std::endl;
		return 1;
	}
	if (g_hip.hipInit)
		g_hip.hipInit(0);
	int count = 0;
	if (g_hip.hipGetDeviceCount(&count) != 0) {
		out << "FAILED (hipGetDeviceCount)" << std::endl;
		return 1;
	}
	if (device < 0 || device >= count) {
		out << "FAILED (ROCm device " << device << " not found)" << std::endl;
		return 1;
	}

	g_hip.hipSetDevice(device);
	char name[256];
	name[0] = 0;
	if (g_hip.hipDeviceGetName(name, (int) sizeof(name), device) != 0) {
		out << "FAILED (hipDeviceGetName)" << std::endl;
		return 1;
	}
	// total device memory via the layout free API (reports on the device
	// selected above)
	size_t freeBytes = 0, totalBytes = 0;
	if (g_hip.hipMemGetInfo(&freeBytes, &totalBytes) != 0
			|| totalBytes == 0) {
		out << "FAILED (hipMemGetInfo)" << std::endl;
		return 1;
	}

	/**
	 * Report how much VRAM the desktop, the driver and other processes
	 * already hold, so the run only fills the free part - populating VRAM
	 * that is in use makes the driver evict and page the buffers around
	 * and collapses the fill speed.
	 */
	out << "VRAM: " << (totalBytes / (1024ull * 1024ull)) << " MB total, "
			<< (freeBytes / (1024ull * 1024ull)) << " MB free, "
			<< ((totalBytes - freeBytes) / (1024ull * 1024ull))
			<< " MB in use (desktop/driver)" << std::endl;

	const unsigned long long chunkBytes =
			(unsigned long long) chunkMB * 1024ull * 1024ull;
	/**
	 * Lazy chunk allocation: the buffers are allocated chunk by chunk
	 * while the run progresses (one slot per possible chunk, filled on
	 * demand). Preallocating up to the last byte of VRAM starves the
	 * driver - on Windows the display and the GPU driver then evict and
	 * page the benchmark buffers around and the fill speed collapses -
	 * so the allocation stops while this much memory is still free.
	 * The headroom is the common rule (total/8, minimum 256 MB, see
	 * VramPolicy.hpp); the earlier total/16 (minimum 128 MB) still left
	 * a Windows card with a display attached almost full and the driver
	 * evicted the chunks around.
	 */
	unsigned long long headroom = vramHeadroomBytes(totalBytes);
	/** one slot per chunk the free memory (minus the headroom) holds;
	 * whole chunks only, the per-chunk check below stays authoritative */
	unsigned long long allocMem = freeBytes > headroom
			? freeBytes - headroom
			: freeBytes;
	unsigned long long partialPlan = 0;
	/** uneven last chunk: the shared plan formula (VramPolicy.hpp) turns
	 * the budget remainder into a smaller final slot */
	unsigned long long capacity =
			vramPlanChunks(allocMem, chunkBytes, &partialPlan);
	const unsigned long long fullSlots =
			partialPlan > 0 ? capacity - 1 : capacity;
	if (maxChunks > 0 && (unsigned long long) maxChunks < capacity)
		capacity = (unsigned long long) maxChunks;
	/** the uneven final slot survived the maxChunks clamp? */
	const bool hasPartial = partialPlan > 0 && fullSlots < capacity;
	const unsigned long long partialBufSize = hasPartial ? partialPlan : 0;
	std::vector<void *> buffers((size_t) capacity, NULL);
	/** size of every slot (0 = not allocated yet): the uneven final slot
	 * is smaller than a full chunk */
	std::vector<size_t> bufferSizes((size_t) capacity, 0);
	/** address range of every chunk allocation (0,0 = unknown), for the
	 * VRAM diagnostics: chunk lines carry it, failing chunks get
	 * clustered by it */
	std::vector<failcluster::Range> addrRanges((size_t) capacity,
			failcluster::Range(0, 0));
	std::atomic<size_t> nextChunk(0);
	/** best chunk speed of this run and the slow-chunk diagnostic budget:
	 * a chunk running at a quarter of the best speed so far gets one
	 * diagnostic line with the free-memory figures and its wall time,
	 * three per run at most */
	std::atomic<double> bestSpeed(0);
	std::atomic<int> slowLogged(0);
	std::atomic<bool> exhausted(false);
	std::atomic<size_t> allocatedChunks(0);
	std::mutex allocMutex;

	const size_t mSIZE = chunkBytes;
	const int mCOUNT = (int) (mSIZE / sizeof(unsigned int));

	// host side reference content (every 32 bit word = 125) and expected CRC
	std::vector<unsigned int> reference((size_t) mCOUNT, FILL_VALUE);
	uint32_t expectedCrc = crc32::compute(reference.data(), mSIZE);
	/** uneven last chunk: the expected CRC of the partial chunk is the
	 * CRC of the matching prefix of the fill pattern */
	const uint32_t partialCrc = hasPartial
			? crc32::compute(reference.data(), (size_t) partialBufSize) : 0;

	out << "Running Bench test on:" << name << std::endl;
	if (stress)
		out << "stress test: continuous fill+verify passes until stopped"
				<< std::endl;
	out << "Lazy chunk allocation, reserving "
			<< headroom / (1024.0 * 1024.0)
			<< " MB VRAM headroom for the driver and the system"
			<< std::endl;
	if (hasPartial)
		out << "last slot: " << partialBufSize / (1024.0 * 1024.0)
				<< " MB (budget remainder)" << std::endl;

	// parallel <= 1 keeps the sequential one-chunk-at-a-time behaviour,
	// parallel > 1 spreads the chunks over one worker per CPU core
	int workers = parallel <= 1 ? 1
			: (int) std::min<size_t>((size_t) parallel, buffers.size());
	if (workers > 1)
		out << "Parallel chunk mode: " << workers
				<< " workers (one chunk per CPU core)" << std::endl;
	std::atomic<bool> stopped(false);
	std::atomic<size_t> failedChunks(0);
	std::atomic<size_t> chunksDone(0);
	std::mutex outMutex;
	std::atomic<bool> fillWarned(false);
	/** allocation problems are only reported once, the stress test retries
	 * the missing chunks on every pass and must not flood the log */
	std::atomic<bool> allocWarned(false);
	/** address ranges of the failing chunks, clustered at the end */
	std::vector<failcluster::Range> failRanges;

	// host pattern for the H2D fallback fill, built once up front so the
	// parallel workers never touch it concurrently
	std::vector<unsigned char> pattern;
	{
		const size_t patBytes = std::min<size_t>(mSIZE, 4u * 1024u * 1024u);
		pattern.assign(patBytes, 0);
		unsigned int *words = (unsigned int *) pattern.data();
		for (size_t w = 0; w < patBytes / 4; w++)
			words[w] = FILL_VALUE;
	}
	/**
	 * Fill one chunk with the canonical content (every word = 125).
	 * hipMemsetD32 writes the 32 bit word 125 into every word in one
	 * device side pass at full memory speed - in memory that is the byte
	 * pattern 7D 00 00 00, exactly what the kernels of the other backends
	 * write. (hipMemset can only write one byte value everywhere, which
	 * would give the words 0x7D7D7D7D, and a pitched width-1 2D memset
	 * is pathologically slow on real hardware.) If the runtime does not
	 * export hipMemsetD32, or the call fails, fall back to copying the
	 * host pattern buffer over the chunk - correct content, but PCIe
	 * bound instead of VRAM speed.
	 */
	auto fillChunk = [&](void *dptr, size_t sz) -> hipError_t {
		if (g_hip.hipMemsetD32 != NULL) {
			hipError_t e = g_hip.hipMemsetD32(dptr, FILL_VALUE, sz / 4);
			if (e == 0)
				return 0;
			if (!fillWarned.exchange(true)) {
				std::lock_guard<std::mutex> lk(outMutex);
				out << "WARNING: hipMemsetD32 failed (" << (int) e
						<< "), falling back to host pattern copies"
						<< std::endl;
			}
		} else if (!fillWarned.exchange(true)) {
			std::lock_guard<std::mutex> lk(outMutex);
			out << "WARNING: hipMemsetD32 not available, filling with host"
					" pattern copies (PCIe bound)" << std::endl;
		}
		for (size_t off = 0; off < sz; off += pattern.size()) {
			const size_t n = std::min(sz - off, pattern.size());
			hipError_t e = g_hip.hipMemcpy((unsigned char *) dptr + off,
					pattern.data(), n, HIP_MEMCPY_HTOH);
			if (e != 0)
				return e;
		}
		return 0;
	};

	/**
	 * Allocate the buffer of chunk b if the device still has room for it
	 * plus the reserved headroom. The check and the allocation are one
	 * unit under the mutex, so parallel workers never overcommit past the
	 * headroom. Returns false when the run must stop (VRAM used up or the
	 * allocation failed); the exhausted flag then stops every worker.
	 */
	auto allocChunk = [&](size_t b, size_t sz, void **outPtr) -> bool {
		std::lock_guard<std::mutex> lk(allocMutex);
		if (buffers[b] != NULL) {
			/** already allocated in an earlier stress pass: re-use it,
			 * no new allocation and no headroom check needed */
			*outPtr = buffers[b];
			return true;
		}
		if (exhausted.load())
			return false;
		size_t freeNow = 0, totalNow = 0;
		if (g_hip.hipMemGetInfo(&freeNow, &totalNow) != 0) {
			exhausted = true;
			if (!allocWarned.exchange(true)) {
				std::lock_guard<std::mutex> outLk(outMutex);
				out << "WARNING: hipMemGetInfo failed, stopping the run after "
						<< allocatedChunks.load() << " chunk(s)" << std::endl;
			}
			return false;
		}
		if ((unsigned long long) freeNow < sz + headroom) {
			exhausted = true;
			if (!allocWarned.exchange(true)) {
				std::lock_guard<std::mutex> outLk(outMutex);
				out << "VRAM used up (" << freeNow / (1024.0 * 1024.0)
						<< " MB free, " << headroom / (1024.0 * 1024.0)
						<< " MB headroom reserved for the driver) after "
						<< allocatedChunks.load() << " chunk(s)" << std::endl;
			}
			return false;
		}
		void *p = NULL;
		if (g_hip.hipMalloc(&p, sz) != 0) {
			exhausted = true;
			if (!allocWarned.exchange(true)) {
				std::lock_guard<std::mutex> outLk(outMutex);
				out << "Problem !!! allocation failed after "
						<< allocatedChunks.load() << " chunk(s)" << std::endl;
			}
			return false;
		}
		buffers[b] = p;
		bufferSizes[b] = sz;
		allocatedChunks++;
		/** the device address range of the allocation, for the VRAM
		 * diagnostics; the pointer itself is the fallback */
		if (g_hip.hipPointerGetAttribute) {
			uint64_t start = 0, size = 0;
			if (g_hip.hipPointerGetAttribute(&start,
					HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR, p) == 0
					&& g_hip.hipPointerGetAttribute(&size,
							HIP_POINTER_ATTRIBUTE_RANGE_SIZE, p) == 0
					&& size > 0)
				addrRanges[b] = failcluster::Range(
						(unsigned long long) start,
						(unsigned long long) (start + size));
		}
		if (addrRanges[b].second == 0)
			addrRanges[b] = failcluster::Range(
					(unsigned long long) (uintptr_t) p,
					(unsigned long long) ((uintptr_t) p + sz));
		*outPtr = p;
		return true;
	};

	auto runWorker = [&]() {
		// the runtime keeps the current device per thread: every worker
		// selects its device itself
		if (g_hip.hipSetDevice)
			g_hip.hipSetDevice(device);
		// per worker stream and timing events
		void *stream = NULL;
		bool haveStream = g_hip.hipStreamCreate && g_hip.hipStreamCreate(&stream)
				== 0;
		void *evStart = NULL, *evEnd = NULL;
		bool haveEvents = g_hip.hipEventCreate && g_hip.hipEventCreate(&evStart)
				== 0 && g_hip.hipEventCreate(&evEnd) == 0;
		// reused across the chunks of this worker: the read back content
		// of one chunk is checked before the next one arrives
		std::vector<unsigned char> readback;
		while (!stopped.load() && !exhausted.load()) {
			// the chunks are pulled from a shared counter and allocated
			// lazily, so the VRAM grows chunk by chunk with the progress
			const size_t b = nextChunk.fetch_add(1);
			if (b >= (size_t) capacity)
				break;
			/** per-chunk size: the last slot is the smaller one when the
			 * budget remainder was allocated as an uneven final chunk */
			const size_t csz = (hasPartial && b + 1 == capacity)
					? partialBufSize : chunkBytes;
			void *dptr = NULL;
			if (!allocChunk(b, csz, &dptr))
				break; /** exhausted: every worker stops at its next check */
			const int nr = (int) b;
			const int memStart = (int) (b * chunkMB);
			const size_t cwords = csz / 4;
			const size_t cszMB = csz >> 20;
			const uint32_t chunkExpectedCrc =
					(csz != chunkBytes) ? partialCrc : expectedCrc;
			/** wall time of the whole chunk window (fill + readback +
			 * CRC): the slow-chunk diagnostic separates GPU time from
			 * host time */
			const std::chrono::steady_clock::time_point chunkStart =
					std::chrono::steady_clock::now();

			if (observer) {
				ChunkResult started;
				started.index = nr;
				started.startMB = memStart;
				started.endMB = memStart + cszMB;
				started.phase = CHUNK_STARTED;
				if (!observer(started)) { /** Stop button was pressed */
					stopped = true;
					break;
				}
			}

			hipError_t err = 0;
			bool timingOk = true;
			double totalMs = 0;
			if (stress) {
				// stress mode: one untimed fill per chunk per pass, the
				// synchronous readback below is ordered after it on the
				// default stream, so no events and no warmup are needed
				err = fillChunk(dptr, csz);
				timingOk = (err == 0);
			} else {
				// fill + time: one warmup, then the timed passes
				err = fillChunk(dptr, csz);
				if (err == 0 && haveStream && haveEvents) {
					g_hip.hipEventRecord(evStart, stream);
					err = fillChunk(dptr, csz);
					g_hip.hipEventRecord(evEnd, stream);
					if (g_hip.hipEventSynchronize(evEnd) != 0)
						err = 1;
				}
				timingOk = (err == 0);
				for (int i = 0; i < repeats && timingOk; i++) {
					auto t0 = std::chrono::steady_clock::now();
					err = fillChunk(dptr, csz);
					auto t1 = std::chrono::steady_clock::now();
					if (err != 0) {
						timingOk = false;
						break;
					}
					if (haveStream && haveEvents) {
						float ms = 0;
						g_hip.hipEventRecord(evStart, stream);
						fillChunk(dptr, csz);
						g_hip.hipEventRecord(evEnd, stream);
						if (g_hip.hipEventSynchronize(evEnd) == 0
								&& g_hip.hipEventElapsedTime(&ms, evStart,
										evEnd) == 0)
							totalMs += ms;
						else
							totalMs += std::chrono::duration<double,
									std::milli>(t1 - t0).count();
					} else {
						totalMs += std::chrono::duration<double,
								std::milli>(t1 - t0).count();
					}
				}
			}

			// read the whole chunk back to the host (the worker reuses its
			// buffer: no per chunk allocation and zeroing)
			bool readOk = false;
			if (timingOk) {
				if (readback.size() < csz)
					readback.resize(csz);
				err = g_hip.hipMemcpy(readback.data(), dptr, csz,
						HIP_MEMCPY_DTOH);
				readOk = (err == 0);
			}

			// crc + artifact check of the read back content
			uint32_t crc = 0;
			size_t artifacts = 0;
			size_t firstBadWord = 0;
			if (readOk) {
				crc = crc32::compute(readback.data(), csz);
				if (crc != chunkExpectedCrc) {
					/** the content is wrong: scan for the bad words so the
					 * log can report how many and where. On a matching CRC
					 * the scan would only cost a full extra pass over the
					 * chunk for a 2^-32 event. */
					const unsigned int *words =
							(const unsigned int *) readback.data();
					for (size_t w = 0; w < cwords; w++) {
						if (words[w] != (unsigned int) FILL_VALUE) {
							if (artifacts == 0)
								firstBadWord = w;
							artifacts++;
						}
					}
				}
			}

			double avgMs = totalMs / repeats;
			bool ok = timingOk && readOk && artifacts == 0
					&& crc == chunkExpectedCrc;
			const double speedGbs =
					(timingOk && avgMs > 0)
							? csz / (double) avgMs / pow(2, 20) : 0;
			/** per chunk memory figures for the log line: the free host
			 * RAM everywhere and the free VRAM (hipMemGetInfo). An
			 * over-allocating run shows up as a shrinking free-VRAM
			 * column; the slow tail as a low speed next to plenty of
			 * free memory */
			const unsigned long long ramAvail = hostAvailBytes();
			unsigned long long vramFree = 0;
			bool haveVram = false;
			{
				size_t fr = 0, tot = 0;
				haveVram = g_hip.hipMemGetInfo(&fr, &tot) == 0;
				vramFree = fr;
			}
			const double prevBest = bestSpeed.load();
			if (speedGbs > prevBest)
				bestSpeed.store(speedGbs);
			const bool slowDiag = speedGbs > 0 && prevBest > 0
					&& speedGbs * 4 < prevBest
					&& slowLogged.fetch_add(1) < 3;

			// stress mode stays quiet on passing chunks: only failures and
			// the per pass summary reach the log
			if (!stress || !ok) {
				std::lock_guard<std::mutex> lk(outMutex);
				out << "Chunk: " << std::setw(3) << nr << " (" << std::setw(4)
						<< memStart << "-" << std::setw(4)
						<< (memStart + cszMB) << ")MB";
				out << " Speed: ";
				if (speedGbs > 0)
					out << std::fixed << std::setprecision(2) << speedGbs
							<< " GByte/s ";
				else
					out << "n/a ";
				out << "crc:" << toHex(crc) << " ";
				/** the device address range of this chunk: the VRAM
				 * diagnostics correlate failing chunks with the
				 * address space they live in */
				if (addrRanges[b].second != 0)
					out << "addr:0x" << std::hex << addrRanges[b].first
							<< "-0x" << addrRanges[b].second << std::dec
							<< " ";
				if (!timingOk)
					out << "error:" << hipError(err) << " ";
				else if (!readOk)
					out << "error:readback failed ";
				if (artifacts > 0)
					out << "artifacts:" << artifacts << "(first@"
							<< firstBadWord << ") ";
				if (readOk && crc != chunkExpectedCrc)
					out << "crc_mismatch(expected:" << toHex(chunkExpectedCrc)
							<< ") ";
				out << (ok ? "OK" : "FAILED");
				out << " [free";
				if (haveVram)
					out << " vram:" << vramFree / (1024ull * 1024ull)
							<< " MB";
				out << " ram:" << ramAvail / (1024ull * 1024ull) << " MB]";
				out << std::endl;
			}

			/** slow-chunk diagnostic: a chunk at a quarter of the best
			 * speed gets one line with the memory figures and the split
			 * between GPU fill time and the whole chunk window */
			if (slowDiag) {
				const unsigned long long wallMs =
						(unsigned long long) std::chrono::duration_cast
								<std::chrono::milliseconds>(
										std::chrono::steady_clock::now()
												- chunkStart).count();
				std::lock_guard<std::mutex> lk(outMutex);
				out << "SLOW CHUNK " << nr << ": " << std::fixed
						<< std::setprecision(2) << speedGbs
						<< " GByte/s, best so far " << prevBest
						<< " - fill " << avgMs << " ms of " << wallMs
						<< " ms wall, free";
				if (haveVram)
					out << " vram:" << vramFree / (1024ull * 1024ull)
							<< " MB";
				out << " ram:" << ramAvail / (1024ull * 1024ull) << " MB, "
						<< chunksDone.load() + 1 << " chunk(s) done so far"
						<< std::endl;
			}

			if (!ok) {
				failedChunks++;
				if (addrRanges[b].second != 0) {
					std::lock_guard<std::mutex> lk(outMutex);
					failRanges.push_back(addrRanges[b]);
				}
			}

			if (observer) {
				ChunkResult done;
				done.phase = CHUNK_DONE;
				done.index = nr;
				done.startMB = memStart;
				done.endMB = memStart + cszMB;
				done.speedGbs = speedGbs;
				done.ok = ok;
				done.crc = crc;
				done.expectedCrc = chunkExpectedCrc;
				done.artifacts = artifacts;
				done.firstBadWord = firstBadWord;
				if (!timingOk)
					done.error = "hip error";
				else if (!readOk)
					done.error = "readback failed";
				observer(done);
			}
			chunksDone++;
		}
		if (haveEvents) {
			g_hip.hipEventDestroy(evStart);
			g_hip.hipEventDestroy(evEnd);
		}
		if (haveStream)
			g_hip.hipStreamDestroy(stream);
	};

	if (stress) {
		// stress mode: the chunk sweep cycles until the observer requests
		// a stop, the continuous load a memory stresser applies. Later
		// passes re-verify the cached chunks, so the pull counter resets
		// and the exhaustion flag clears (no new allocation happens for
		// chunks that are already there).
		size_t pass = 0;
		do {
			pass++;
			if (pass > 1) {
				nextChunk = 0;
				exhausted = false;
			}
			if (workers <= 1) {
				runWorker();
			} else {
				std::vector<std::thread> threads;
				for (int t = 0; t < workers; t++)
					threads.push_back(std::thread(runWorker));
				for (size_t t = 0; t < threads.size(); t++)
					threads[t].join();
			}
			if (!stopped.load()) {
				std::lock_guard<std::mutex> lk(outMutex);
				out << "Stress pass " << pass << ": " << chunksDone.load()
						<< " chunk(s) verified, " << failedChunks.load()
						<< " error(s)" << std::endl;
			}
		} while (!stopped.load());
	} else if (workers <= 1) {
		runWorker();
	} else {
		std::vector<std::thread> threads;
		for (int t = 0; t < workers; t++)
			threads.push_back(std::thread(runWorker));
		for (size_t t = 0; t < threads.size(); t++)
			threads[t].join();
	}

	/** the real byte total: the uneven final slot is smaller than a full
	 * chunk, so the size sum replaces the count times chunkBytes
	 * (allocBytes: totalBytes is the device total from hipMemGetInfo) */
	unsigned long long allocBytes = 0;
	for (size_t i = 0; i < bufferSizes.size(); i++)
		allocBytes += bufferSizes[i];
	out << "allocated " << allocBytes << " bytes "
			<< std::fixed << std::setprecision(2)
			<< (double) allocBytes / (1024.0 * 1024.0 * 1024.0)
			<< " GB" << std::endl;

	if (allocatedChunks.load() == 0) {
		out << "FAILED (no buffers allocated)" << std::endl;
		return 1;
	}

	for (size_t i = 0; i < buffers.size(); i++)
		if (buffers[i] != NULL)
			g_hip.hipFree(buffers[i]);

	// VRAM diagnostics: cluster the failing chunks by their address range
	if (failedChunks.load() > 0 && !failRanges.empty()) {
		std::lock_guard<std::mutex> lk(outMutex);
		failcluster::report(out, failcluster::merge(failRanges), "", true);
	}

	if (stopped.load()) {
		if (stress)
			out << "STOPPED (user requested stop): " << chunksDone.load()
					<< " chunk(s) verified, " << failedChunks.load()
					<< " error(s)" << std::endl;
		else
			out << "STOPPED (user requested stop) after "
					<< chunksDone.load() << " chunk(s)" << std::endl;
		/** a stress run that found errors stays FAILED even when stopped */
		return stress && failedChunks.load() > 0 ? 1 : 2;
	}
	if (failedChunks.load() > 0) {
		out << "RESULT: FAILED (" << failedChunks.load() << "/"
				<< chunksDone.load()
				<< " chunks with crc/error/artifact problems)" << std::endl;
		return 1;
	}
	out << "RESULT: OK (" << chunksDone.load()
			<< " chunks verified, crc:" << toHex(expectedCrc);
	/** the uneven final chunk verifies against the CRC of its own
	 * prefix, not the full chunk CRC */
	if (hasPartial)
		out << ", last chunk " << partialBufSize / (1024.0 * 1024.0)
				<< " MB crc:" << toHex(partialCrc);
	out << ")" << std::endl;
	return 0;
}

}
