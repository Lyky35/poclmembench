// ---------------------------------------------------------------------------
// poclmembench WinGUI - CUDA memory benchmark backend
//
// Talks to the NVIDIA driver through nvcuda.dll which is loaded dynamically
// at runtime (LoadLibrary + GetProcAddress), so linking needs no CUDA SDK.
// The fill kernel arrives as embedded PTX (four variants, see
// CudaKernelPTX.hpp) and is JIT compiled by the driver; the PTX ladder
// covers NVIDIA drivers from CUDA 5.0 (2013) up and GPUs from Kepler up.
// ---------------------------------------------------------------------------
#include <windows.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "CudaBackend.hpp"
#include "Crc32.hpp"
#include "VramPolicy.hpp"
#include "CudaKernelPTX.hpp"
#include "FailCluster.hpp"

namespace {

// ------------------------------------------------------- CUDA driver API types
typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
typedef unsigned long long CUdeviceptr;

typedef CUresult (*PFN_cuInit)(unsigned);
typedef CUresult (*PFN_cuDeviceGetCount)(int *);
typedef CUresult (*PFN_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*PFN_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*PFN_cuDeviceTotalMem)(size_t *, CUdevice);
typedef CUresult (*PFN_cuCtxCreate)(CUcontext *, unsigned, CUdevice);
typedef CUresult (*PFN_cuCtxDestroy)(CUcontext);
typedef CUresult (*PFN_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*PFN_cuMemFree)(CUdeviceptr);
typedef CUresult (*PFN_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*PFN_cuModuleGetFunction)(CUfunction *, CUmodule,
		const char *);
typedef CUresult (*PFN_cuModuleUnload)(CUmodule);
typedef CUresult (*PFN_cuStreamCreate)(CUstream *, unsigned);
typedef CUresult (*PFN_cuStreamDestroy)(CUstream);
typedef CUresult (*PFN_cuEventCreate)(CUevent *, unsigned);
/** the second parameter is the stream the event is recorded on */
typedef CUresult (*PFN_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*PFN_cuEventSynchronize)(CUevent);
typedef CUresult (*PFN_cuEventElapsedTime)(float *, CUevent, CUevent);
typedef CUresult (*PFN_cuEventDestroy)(CUevent);
typedef CUresult (*PFN_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*PFN_cuCtxPushCurrent)(CUcontext);
typedef CUresult (*PFN_cuCtxPopCurrent)(CUcontext *);
typedef const char * (*PFN_cuGetErrorString)(CUresult);
typedef CUresult (*PFN_cuDriverGetVersion)(int *);
typedef CUresult (*PFN_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (*PFN_cuCtxSynchronize)(void);
/** allocation address ranges for the VRAM diagnostics (optional) */
typedef CUresult (*PFN_cuMemGetAddressRange)(CUdeviceptr *, size_t *,
		CUdeviceptr);
/** free/total device memory: tells how much VRAM the desktop and the
 * driver already use, so the benchmark only fills the free part */
typedef CUresult (*PFN_cuMemGetInfo)(size_t *, size_t *);

/** the first export that exists. Functions whose signature changed for
 * 64 bit Windows got a _v2 suffix in CUDA 4.0; the plain names are the
 * pre 4.0 originals and some of them are gone from recent nvcuda.dll,
 * while the _v2 names are missing from drivers older than CUDA 4.0 -
 * trying both keeps one binary working from CUDA 5.0 drivers to the
 * present */
static FARPROC loadSym(HMODULE dll, const char *first,
		const char *second = NULL) {
	FARPROC p = GetProcAddress(dll, first);
	if (!p && second)
		p = GetProcAddress(dll, second);
	return p;
}
typedef CUresult (*PFN_cuLaunchKernel)(CUfunction, unsigned, unsigned,
		unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **,
		void **);

/** all driver entry points used by the backend */
struct CudaApi {
	HMODULE dll;
	PFN_cuInit cuInit;
	PFN_cuDeviceGetCount cuDeviceGetCount;
	PFN_cuDeviceGet cuDeviceGet;
	PFN_cuDeviceGetName cuDeviceGetName;
	PFN_cuDeviceTotalMem cuDeviceTotalMem;
	PFN_cuCtxCreate cuCtxCreate;
	PFN_cuCtxDestroy cuCtxDestroy;
	PFN_cuMemAlloc cuMemAlloc;
	PFN_cuMemFree cuMemFree;
	PFN_cuModuleLoadData cuModuleLoadData;
	PFN_cuModuleGetFunction cuModuleGetFunction;
	PFN_cuModuleUnload cuModuleUnload;
	PFN_cuStreamCreate cuStreamCreate;
	PFN_cuStreamDestroy cuStreamDestroy;
	PFN_cuEventCreate cuEventCreate;
	PFN_cuEventRecord cuEventRecord;
	PFN_cuEventSynchronize cuEventSynchronize;
	PFN_cuEventElapsedTime cuEventElapsedTime;
	PFN_cuEventDestroy cuEventDestroy;
	PFN_cuMemcpyDtoH cuMemcpyDtoH;
	PFN_cuLaunchKernel cuLaunchKernel;
	PFN_cuCtxPushCurrent cuCtxPushCurrent;
	PFN_cuCtxPopCurrent cuCtxPopCurrent;
	PFN_cuGetErrorString cuGetErrorString;
	/** diagnostics only, optional */
	PFN_cuDriverGetVersion cuDriverGetVersion;
	PFN_cuDeviceGetAttribute cuDeviceGetAttribute;
	/** optional; NULL skips the kernel validation launch */
	PFN_cuCtxSynchronize cuCtxSynchronize;
	/** optional: allocation address ranges for the VRAM diagnostics */
	PFN_cuMemGetAddressRange cuMemGetAddressRange;
	/** free/total device memory for the "VRAM in use" report (optional) */
	PFN_cuMemGetInfo cuMemGetInfo;

	CudaApi() :
			dll(NULL), cuInit(NULL), cuDeviceGetCount(NULL), cuDeviceGet(NULL),
			cuDeviceGetName(NULL), cuDeviceTotalMem(NULL), cuCtxCreate(NULL),
			cuCtxDestroy(NULL), cuMemAlloc(NULL), cuMemFree(NULL),
			cuModuleLoadData(NULL), cuModuleGetFunction(NULL),
			cuModuleUnload(NULL), cuStreamCreate(NULL), cuStreamDestroy(NULL),
			cuEventCreate(NULL), cuEventRecord(NULL),
			cuEventSynchronize(NULL), cuEventElapsedTime(NULL),
			cuEventDestroy(NULL), cuMemcpyDtoH(NULL), cuLaunchKernel(NULL),
		cuCtxPushCurrent(NULL), cuCtxPopCurrent(NULL),
		cuGetErrorString(NULL), cuDriverGetVersion(NULL),
		cuDeviceGetAttribute(NULL), cuCtxSynchronize(NULL),
		cuMemGetAddressRange(NULL), cuMemGetInfo(NULL) {
	}

	bool load() {
		if (dll)
			return true;
		dll = LoadLibraryA("nvcuda.dll");
		if (!dll)
			return false;
		cuInit = (PFN_cuInit) loadSym(dll, "cuInit");
		cuDeviceGetCount = (PFN_cuDeviceGetCount) loadSym(dll,
				"cuDeviceGetCount");
		cuDeviceGet = (PFN_cuDeviceGet) loadSym(dll, "cuDeviceGet");
		cuDeviceGetName = (PFN_cuDeviceGetName) loadSym(dll,
				"cuDeviceGetName");
		cuDeviceTotalMem = (PFN_cuDeviceTotalMem) loadSym(dll,
				"cuDeviceTotalMem_v2", "cuDeviceTotalMem");
		cuCtxCreate = (PFN_cuCtxCreate) loadSym(dll, "cuCtxCreate_v2",
				"cuCtxCreate");
		cuCtxDestroy = (PFN_cuCtxDestroy) loadSym(dll, "cuCtxDestroy_v2",
				"cuCtxDestroy");
		cuMemAlloc = (PFN_cuMemAlloc) loadSym(dll, "cuMemAlloc_v2",
				"cuMemAlloc");
		cuMemFree = (PFN_cuMemFree) loadSym(dll, "cuMemFree_v2",
				"cuMemFree");
		cuModuleLoadData = (PFN_cuModuleLoadData) loadSym(dll,
				"cuModuleLoadData");
		cuModuleGetFunction = (PFN_cuModuleGetFunction) loadSym(dll,
				"cuModuleGetFunction");
		cuModuleUnload = (PFN_cuModuleUnload) loadSym(dll, "cuModuleUnload");
		cuStreamCreate = (PFN_cuStreamCreate) loadSym(dll, "cuStreamCreate_v2",
				"cuStreamCreate");
		cuStreamDestroy = (PFN_cuStreamDestroy) loadSym(dll,
				"cuStreamDestroy_v2", "cuStreamDestroy");
		cuEventCreate = (PFN_cuEventCreate) loadSym(dll, "cuEventCreate",
				"cuEventCreate_v2");
		cuEventRecord = (PFN_cuEventRecord) loadSym(dll, "cuEventRecord");
		cuEventSynchronize = (PFN_cuEventSynchronize) loadSym(dll,
				"cuEventSynchronize");
		// _v2 first: recent nvcuda.dll may have dropped the plain export
		cuEventElapsedTime = (PFN_cuEventElapsedTime) loadSym(dll,
				"cuEventElapsedTime_v2", "cuEventElapsedTime");
		cuEventDestroy = (PFN_cuEventDestroy) loadSym(dll,
				"cuEventDestroy_v2", "cuEventDestroy");
		cuMemcpyDtoH = (PFN_cuMemcpyDtoH) loadSym(dll, "cuMemcpyDtoH_v2",
				"cuMemcpyDtoH");
		cuLaunchKernel = (PFN_cuLaunchKernel) loadSym(dll, "cuLaunchKernel");
		cuCtxPushCurrent = (PFN_cuCtxPushCurrent) loadSym(dll,
				"cuCtxPushCurrent_v2", "cuCtxPushCurrent");
		cuCtxPopCurrent = (PFN_cuCtxPopCurrent) loadSym(dll,
				"cuCtxPopCurrent_v2", "cuCtxPopCurrent");
		cuGetErrorString = (PFN_cuGetErrorString) loadSym(dll,
				"cuGetErrorString_v2", "cuGetErrorString");
		// diagnostics only, optional: device identity for the log
		cuDriverGetVersion = (PFN_cuDriverGetVersion) loadSym(dll,
				"cuDriverGetVersion");
		cuDeviceGetAttribute = (PFN_cuDeviceGetAttribute) loadSym(dll,
				"cuDeviceGetAttribute");
		// optional: kernel validation launch
		cuCtxSynchronize = (PFN_cuCtxSynchronize) loadSym(dll,
				"cuCtxSynchronize");
		// optional: VRAM diagnostics - allocation address ranges
		cuMemGetAddressRange = (PFN_cuMemGetAddressRange) loadSym(dll,
				"cuMemGetAddressRange_v2", "cuMemGetAddressRange");
		// optional: free/total memory for the "VRAM in use" report
		cuMemGetInfo = (PFN_cuMemGetInfo) loadSym(dll, "cuMemGetInfo_v2",
				"cuMemGetInfo");
		if (!cuInit || !cuDeviceGetCount || !cuDeviceGet || !cuDeviceGetName
				|| !cuDeviceTotalMem || !cuCtxCreate || !cuCtxDestroy
				|| !cuMemAlloc || !cuMemFree || !cuModuleLoadData
				|| !cuModuleGetFunction || !cuModuleUnload || !cuStreamCreate
			|| !cuStreamDestroy || !cuEventCreate
				|| !cuEventRecord || !cuEventSynchronize || !cuEventElapsedTime
				|| !cuEventDestroy || !cuMemcpyDtoH || !cuLaunchKernel) {
			FreeLibrary(dll);
			dll = NULL;
			return false;
		}
		return true;
	}
};

CudaApi g_cuda;

// ------------------------------------------------------- NVML (optional)
/**
 * NVIDIA Management Library - the driver companion for temperature and
 * health queries. Loaded dynamically from nvml.dll, fully optional: no
 * dll, no init or no support -> the memory sensor lines are skipped.
 * The public NVML API exposes the GPU die temperature and the memory
 * throttle thresholds, not per VRAM module sensors - those stay internal
 * to the driver and the board firmware (hwinfo-style per module temps
 * have no public API on any vendor).
 */
typedef struct nvmlDeviceSt *nvmlDevice;

/** nvmlTemperature_v1_t: struct version, sensor, temperature in C */
struct NvmlTemperature {
	unsigned version;
	int sensorType;
	int temperature;
};

struct NvmlApi {
	HMODULE dll;
	int (*nvmlInit)(void);
	int (*nvmlDeviceGetCount)(unsigned *);
	int (*nvmlDeviceGetHandleByIndex)(unsigned, nvmlDevice *);
	int (*nvmlDeviceGetName)(nvmlDevice, char *, unsigned);
	/** nvmlDeviceGetTemperatureV (new) / nvmlDeviceGetTemperature (old) */
	int (*nvmlGetTemperatureV)(nvmlDevice, NvmlTemperature *);
	int (*nvmlGetTemperature)(nvmlDevice, int, unsigned *);
	int (*nvmlGetTemperatureThreshold)(nvmlDevice, int, unsigned *);

	NvmlApi() :
			dll(NULL), nvmlInit(NULL), nvmlDeviceGetCount(NULL),
			nvmlDeviceGetHandleByIndex(NULL), nvmlDeviceGetName(NULL),
			nvmlGetTemperatureV(NULL), nvmlGetTemperature(NULL),
			nvmlGetTemperatureThreshold(NULL) {
	}

	bool load() {
		if (dll)
			return true;
		dll = LoadLibraryA("nvml.dll");
		if (!dll)
			return false;
		// _v2 first: recent nvml.dll may have dropped the plain exports
		nvmlInit = (int (*)(void)) (void *) loadSym(dll, "nvmlInit_v2",
				"nvmlInit");
		nvmlDeviceGetCount = (int (*)(unsigned *)) (void *) loadSym(dll,
				"nvmlDeviceGetCount_v2", "nvmlDeviceGetCount");
		nvmlDeviceGetHandleByIndex = (int (*)(unsigned, nvmlDevice *))
				(void *) loadSym(dll, "nvmlDeviceGetHandleByIndex_v2",
						"nvmlDeviceGetHandleByIndex");
		nvmlDeviceGetName = (int (*)(nvmlDevice, char *, unsigned)) (void *)
				loadSym(dll, "nvmlDeviceGetName");
		/** the V variant is the current one, the plain name the old
		 * export - both take the same arguments on the wire */
		nvmlGetTemperatureV = (int (*)(nvmlDevice, NvmlTemperature *))
				(void *) loadSym(dll, "nvmlDeviceGetTemperatureV");
		nvmlGetTemperature = (int (*)(nvmlDevice, int, unsigned *)) (void *)
				loadSym(dll, "nvmlDeviceGetTemperature");
		nvmlGetTemperatureThreshold = (int (*)(nvmlDevice, int, unsigned *))
				(void *) loadSym(dll, "nvmlDeviceGetTemperatureThreshold");
		return nvmlInit && nvmlDeviceGetCount
				&& nvmlDeviceGetHandleByIndex;
	}
};

NvmlApi g_nvml;
/** 0 = not tried yet, 1 = ready, 2 = unavailable (never retry) */
int g_nvmlState = 0;

bool nvmlReady() {
	if (g_nvmlState == 1)
		return true;
	if (g_nvmlState == 2)
		return false;
	g_nvmlState = 2;
	if (!g_nvml.load())
		return false;
	if (g_nvml.nvmlInit() == 0)
		g_nvmlState = 1;
	return g_nvmlState == 1;
}

/**
 * One NVML reading for the log: GPU die temperature and the memory
 * throttle threshold (NVML_TEMPERATURE_THRESHOLD_MEM_MAX, the temperature
 * at which the driver starts throttling for the VRAM). deviceIdx is the
 * CUDA device index - NVML enumerates by PCI bus order, the name line
 * shows which GPU the reading belongs to.
 */
void nvmlReport(std::ostream &out, int deviceIdx, const char *when) {
	if (!nvmlReady()) {
		out << "memory sensors: NVML unavailable (nvml.dll not loaded)"
				<< std::endl;
		return;
	}
	nvmlDevice dev = NULL;
	if (g_nvml.nvmlDeviceGetHandleByIndex((unsigned) deviceIdx, &dev) != 0
			|| dev == NULL) {
		out << "memory sensors: NVML device " << deviceIdx
				<< " not available" << std::endl;
		return;
	}
	char name[128];
	memset(name, 0, sizeof(name));
	if (g_nvml.nvmlDeviceGetName)
		g_nvml.nvmlDeviceGetName(dev, name, sizeof(name));
	int dieTemp = -1;
	if (g_nvml.nvmlGetTemperatureV) {
		NvmlTemperature t;
		memset(&t, 0, sizeof(t));
		t.version = (unsigned) (sizeof(t) | (1u << 24));
		t.sensorType = 0; /** NVML_TEMPERATURE_GPU */
		if (g_nvml.nvmlGetTemperatureV(dev, &t) == 0)
			dieTemp = t.temperature;
	} else if (g_nvml.nvmlGetTemperature) {
		unsigned t = 0;
		if (g_nvml.nvmlGetTemperature(dev, 0, &t) == 0)
			dieTemp = (int) t;
	}
	unsigned memMax = 0;
	bool haveMemMax = false;
	/** NVML_TEMPERATURE_THRESHOLD_MEM_MAX = 2 */
	if (g_nvml.nvmlGetTemperatureThreshold
			&& g_nvml.nvmlGetTemperatureThreshold(dev, 2, &memMax) == 0)
		haveMemMax = true;
	out << "memory sensors (" << when << ", NVML";
	if (name[0] != '\0')
		out << ", " << name;
	out << "): ";
	if (dieTemp >= 0)
		out << "GPU die " << dieTemp << " C";
	else
		out << "GPU die n/a";
	if (haveMemMax)
		out << ", memory throttle threshold " << memMax << " C";
	else
		out << ", memory throttle threshold n/a";
	out << std::endl;
}

/** value written by the fill kernel, 125 = 0x7D per byte of the int4 */
const int FILL_VALUE = 125;
const unsigned BLOCK_SIZE = 256;

/** driver error text, empty when cuGetErrorString is unavailable */
std::string cudaError(CUresult r) {
	if (!g_cuda.cuGetErrorString)
		return std::string();
	const char *s = g_cuda.cuGetErrorString(r);
	return s ? std::string(s) : std::string();
}

std::string toHex(uint32_t value) {
	std::ostringstream os;
	os << "0x" << std::hex << std::setw(8) << std::setfill('0') << value;
	return os.str();
}

}

// ---------------------------------------------------------------------------
namespace cudaBackend {

bool compiledIn() {
	return true; // driver API is loaded dynamically, always available in code
}

bool available() {
	if (!g_cuda.load())
		return false;
	if (g_cuda.cuInit(0) != 0)
		return false;
	int count = 0;
	if (g_cuda.cuDeviceGetCount(&count) != 0)
		return false;
	return count > 0;
}

std::vector<BackendDeviceInfo> enumerate() {
	std::vector<BackendDeviceInfo> list;
	if (!available())
		return list;
	int count = 0;
	g_cuda.cuDeviceGetCount(&count);
	for (int i = 0; i < count; i++) {
		CUdevice dev = 0;
		if (g_cuda.cuDeviceGet(&dev, i) != 0)
			continue;
		char name[256];
		memset(name, 0, sizeof(name));
		g_cuda.cuDeviceGetName(name, sizeof(name), dev);
		size_t mem = 0;
		g_cuda.cuDeviceTotalMem(&mem, dev);
		BackendDeviceInfo info;
		info.name = name;
		info.vendor = "NVIDIA Corporation";
		info.globalMem = (unsigned long long) mem;
		/** cuMemGetInfo needs a current context, and enumerate() must
		 * not create one just to read a number the GUI only uses to plan
		 * the chunk map - run() queries the free VRAM (and the log
		 * carries it), the map falls back to the total */
		info.freeMem = 0;
		info.isGpu = true;
		info.kind = BACKEND_CUDA;
		list.push_back(info);
	}
	return list;
}

std::string unavailableReason() {
	if (!g_cuda.load())
		return "nvcuda.dll could not be loaded (no NVIDIA driver?)";
	if (g_cuda.cuInit(0) != 0)
		return "cuInit failed (driver not usable)";
	int count = 0;
	if (g_cuda.cuDeviceGetCount(&count) != 0)
		return "cuDeviceGetCount failed";
	if (count == 0)
		return "the driver reports no CUDA devices";
	return std::string();
}

int driverVersion() {
	if (!g_cuda.load())
		return 0;
	int version = 0;
	if (g_cuda.cuDriverGetVersion)
		g_cuda.cuDriverGetVersion(&version);
	return version;
}

int run(int deviceIdx, int chunkMB, int repeats, std::ostream &out,
		const ChunkObserver &observer, int parallel, int ptxRung,
		int stress) {
	if (chunkMB <= 0 || repeats <= 0) {
		out << "FAILED (invalid chunk size or repeats)" << std::endl;
		return 1;
	}
	if (!g_cuda.load()) {
		out << "FAILED (nvcuda.dll could not be loaded)" << std::endl;
		return 1;
	}
	if (g_cuda.cuInit(0) != 0) {
		out << "FAILED (cuInit)" << std::endl;
		return 1;
	}
	int count = 0;
	g_cuda.cuDeviceGetCount(&count);
	if (deviceIdx < 0 || deviceIdx >= count) {
		out << "FAILED (CUDA device " << deviceIdx << " not found)" << std::endl;
		return 1;
	}

	CUdevice dev = 0;
	g_cuda.cuDeviceGet(&dev, deviceIdx);
	char deviceName[256];
	memset(deviceName, 0, sizeof(deviceName));
	g_cuda.cuDeviceGetName(deviceName, sizeof(deviceName), dev);
	size_t totalMem = 0;
	g_cuda.cuDeviceTotalMem(&totalMem, dev);

	// device identity for the log (name, compute capability, memory,
	// driver version) - the driver API counterpart of memtestG80's
	// cudaGetDeviceProperties report; it identifies unusual cards such
	// as the CMP 170HX (GA100, compute capability 8.0, on patched data
	// center drivers) from the log alone
	int ccMajor = 0, ccMinor = 0;
	if (g_cuda.cuDeviceGetAttribute) {
		// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR
		g_cuda.cuDeviceGetAttribute(&ccMajor, 75, dev);
		g_cuda.cuDeviceGetAttribute(&ccMinor, 76, dev);
	}
	int driverVersion = 0;
	if (g_cuda.cuDriverGetVersion)
		g_cuda.cuDriverGetVersion(&driverVersion);
	out << "CUDA device " << deviceIdx << ": " << deviceName
			<< ", compute capability " << ccMajor << "." << ccMinor << ", "
			<< (totalMem / (1024ull * 1024ull)) << " MB, driver API "
			<< driverVersion << std::endl;

	// memory geometry for the VRAM diagnostics: clock and bus width tell
	// the theoretical bandwidth the fill speed is compared against
	int memClockKhz = 0, busWidth = 0;
	if (g_cuda.cuDeviceGetAttribute) {
		// CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE / GLOBAL_MEMORY_BUS_WIDTH
		g_cuda.cuDeviceGetAttribute(&memClockKhz, 36, dev);
		g_cuda.cuDeviceGetAttribute(&busWidth, 37, dev);
	}
	if (memClockKhz > 0 && busWidth > 0)
		out << "memory: clock " << memClockKhz / 1000 << " MHz, bus width "
				<< busWidth << " bit" << std::endl;
	nvmlReport(out, deviceIdx, "at start");

	CUcontext ctx = NULL;
	if (g_cuda.cuCtxCreate(&ctx, 0, dev) != 0) {
		out << "FAILED (cuCtxCreate)" << std::endl;
		return 1;
	}

	/**
	 * Free vs. total VRAM: the desktop, the driver and any other process
	 * already hold part of the memory, and cuMemGetInfo (needs a current
	 * context, hence here) reports what is actually left. The benchmark
	 * fills only the free part - populating VRAM that is already in use
	 * makes the driver evict and page the buffers around and collapses
	 * the fill speed. Without the query the run falls back to the total.
	 */
	size_t freeMem = 0;
	bool haveFree = false;
	if (g_cuda.cuMemGetInfo) {
		size_t tot = 0;
		if (g_cuda.cuMemGetInfo(&freeMem, &tot) == 0 && tot > 0) {
			haveFree = true;
			out << "VRAM: " << (tot / (1024ull * 1024ull)) << " MB total, "
					<< (freeMem / (1024ull * 1024ull)) << " MB free, "
					<< ((tot - freeMem) / (1024ull * 1024ull))
					<< " MB in use (desktop/driver)" << std::endl;
		}
	}

	// JIT compile the embedded PTX and resolve the fill kernel. The
	// ladder runs from the newest PTX ISA down to ISA 3.1: a driver
	// rejects PTX newer than its own era, and a rung whose target is
	// newer than the GPU (sm_50 on Kepler) is rejected too - forward
	// compatible JIT lets the old sm_30 rungs cover every newer GPU.
	// Every variant must pass a small validation launch before it is
	// accepted, so a deferred JIT failure cannot slip through as
	// "loaded"; the rung that loaded is named in the log, and when all
	// variants fail the log carries every attempt's cu result code.
	struct PtxVariant {
		const char *name;
		const char *ptx;
	};
	static const PtxVariant kPtxVariants[] = {
		{ "compat PTX, sm_50, PTX ISA 6.4", CUDA_FILL_KERNEL_PTX_COMPAT },
		{ "PTX, sm_75, PTX ISA 6.4", CUDA_FILL_KERNEL_PTX },
		{ "legacy PTX, sm_30, PTX ISA 4.0", CUDA_FILL_KERNEL_PTX_LEGACY },
		{ "ancient PTX, sm_30, PTX ISA 3.1", CUDA_FILL_KERNEL_PTX_ANCIENT },
	};
	const size_t variantCount =
			sizeof(kPtxVariants) / sizeof(kPtxVariants[0]);
	// PTX era selection of the GUI: 0 = auto (all rungs, newest first),
	// 1 = CUDA 10.1+ (both PTX ISA 6.4 rungs), 2 = CUDA 6.0-10.0
	// (PTX ISA 4.0 rung), 3 = CUDA 5.0-5.5 (PTX ISA 3.1 rung); values
	// outside 0..3 behave like auto
	size_t firstVariant = 0;
	size_t lastVariant = variantCount - 1;
	if (ptxRung == 1) {
		firstVariant = 0;
		lastVariant = 1;
	} else if (ptxRung == 2) {
		firstVariant = 2;
		lastVariant = 2;
	} else if (ptxRung == 3) {
		firstVariant = 3;
		lastVariant = 3;
	}
	CUmodule module = NULL;
	CUfunction function = NULL;
	int loadedVariant = -1;
	std::string attempts;
	for (size_t v = firstVariant; v <= lastVariant; v++) {
		CUresult r = g_cuda.cuModuleLoadData(&module, kPtxVariants[v].ptx);
		if (r == 0)
			r = g_cuda.cuModuleGetFunction(&function, module, "membench_fill");
		// validation launch: 4 KiB, one block, every thread in range
		CUresult lr = 0;
		if (r == 0 && function && g_cuda.cuCtxSynchronize) {
			CUdeviceptr testPtr = 0;
			if (g_cuda.cuMemAlloc(&testPtr, 4096) == 0) {
				int n = 256; /** 4096 bytes / 16 byte int4 vectors */
				void *args[2] = { &testPtr, &n };
				lr = g_cuda.cuLaunchKernel(function, 1, 1, 1, BLOCK_SIZE, 1, 1,
						0, NULL, args, NULL);
				if (lr == 0)
					lr = g_cuda.cuCtxSynchronize();
				g_cuda.cuMemFree(testPtr);
			}
			/** no memory at all: the allocation loop below reports it */
		}
		if (r == 0 && function && lr == 0) {
			loadedVariant = (int) v;
			break;
		}
		if (!attempts.empty())
			attempts += "; ";
		CUresult shown = r != 0 ? r : lr;
		attempts += kPtxVariants[v].name;
		{
			std::ostringstream a;
			a << ": cu " << shown;
			std::string why = cudaError(shown);
			if (!why.empty())
				a << " (" << why << ")";
			attempts += a.str();
		}
		if (module)
			g_cuda.cuModuleUnload(module);
		module = NULL;
		function = NULL;
	}
	if (loadedVariant < 0) {
		out << "FAILED (kernel JIT/load, "
				<< (ptxRung >= 1 && ptxRung <= 3
						? std::string("selected PTX rung rejected")
						: std::string("all ")
								+ std::to_string(lastVariant - firstVariant
										+ 1) + " PTX variants rejected")
				<< "): " << attempts << std::endl;
		g_cuda.cuCtxDestroy(ctx);
		return 1;
	}
	out << "kernel: " << kPtxVariants[loadedVariant].name << " loaded"
			<< std::endl;
	if (stress)
		out << "stress test: continuous fill+verify passes until stopped"
				<< std::endl;

	// allocate chunks until the free device memory is used up, same
	// formula as OclEngine::AllocBuffers() but over the free part only:
	// VRAM that is already in use stays untouched. The headroom (total/8,
	// minimum 256 MB, see VramPolicy.hpp) is left for the desktop, the
	// driver and the system so the run cannot starve them - the earlier
	// total/16 still filled a Windows card with a display attached to the
	// brim and the driver evicted and paged the chunks around. Without
	// the free query the total is used.
	const unsigned long long chunkBytes =
			(unsigned long long) chunkMB * 1024ull * 1024ull;
	unsigned long long allocMem = totalMem;
	if (haveFree) {
		unsigned long long headroom = vramHeadroomBytes(totalMem);
		allocMem = freeMem > headroom ? freeMem - headroom : freeMem;
	}
	std::vector<CUdeviceptr> buffers;
	/** size of every allocated buffer: the uneven final chunk is smaller
	 * than a full one */
	std::vector<size_t> bufferSizes;
	/** address range of every chunk allocation, for the VRAM diagnostics
	 * (chunk lines carry it, failing chunks get clustered by it) */
	std::vector<failcluster::Range> addrRanges;
	/** uneven last chunk: the shared plan formula (VramPolicy.hpp) turns
	 * the budget remainder into a smaller final allocation */
	unsigned long long partialPlan = 0;
	const size_t plannedChunks =
			vramPlanChunks(allocMem, chunkBytes, &partialPlan);
	const size_t partialBufSize = (size_t) partialPlan;
	const size_t fullChunks =
			partialBufSize > 0 ? plannedChunks - 1 : plannedChunks;
	if (partialBufSize > 0)
		out << "last chunk: " << partialBufSize / (1ull << 20)
				<< " MB (budget remainder)" << std::endl;
	for (size_t i = 0; i < plannedChunks; i++) {
		const size_t csz =
				(i == fullChunks) ? partialBufSize : (size_t) chunkBytes;
		CUdeviceptr p = 0;
		if (g_cuda.cuMemAlloc(&p, csz) == 0) {
			buffers.push_back(p);
			bufferSizes.push_back(csz);
			/** the driver knows the exact allocation range; fall back to
			 * the pointer itself, which is the allocation base for our
			 * own cuMemAlloc results */
			CUdeviceptr base = p;
			size_t rangeSize = csz;
			if (g_cuda.cuMemGetAddressRange) {
				CUdeviceptr rbase = 0;
				size_t rsize = 0;
				if (g_cuda.cuMemGetAddressRange(&rbase, &rsize, p) == 0) {
					base = rbase;
					rangeSize = rsize;
				}
			}
			addrRanges.push_back(failcluster::Range(
					(unsigned long long) base,
					(unsigned long long) ((unsigned long long) base
							+ rangeSize)));
		} else {
			out << "Problem !!! allocation failed after " << buffers.size()
					<< " chunk(s)" << std::endl;
			break;
		}
	}
	if (buffers.empty()) {
		out << "FAILED (no buffers allocated)" << std::endl;
		g_cuda.cuModuleUnload(module);
		g_cuda.cuCtxDestroy(ctx);
		return 1;
	}
	/** the real byte total: the partial final buffer is smaller than a
	 * full chunk, so the size sum replaces the count times chunkBytes */
	unsigned long long totalBytes = 0;
	for (size_t i = 0; i < bufferSizes.size(); i++)
		totalBytes += bufferSizes[i];
	out << "allocated " << totalBytes << " bytes "
			<< std::fixed << std::setprecision(2)
			<< (double) totalBytes / (1024.0 * 1024.0 * 1024.0)
			<< " GB" << std::endl;

	const unsigned long long mSIZE = chunkBytes;
	const int mCOUNT = (int) (mSIZE / sizeof(int)); // number of int32 words

	// host side reference content (every int32 word = 125, exactly what the
	// kernel's (int4)125 writes) and expected CRC
	std::vector<unsigned int> reference((size_t) mCOUNT, FILL_VALUE);
	uint32_t expectedCrc = crc32::compute(reference.data(), (size_t) mSIZE);
	/** uneven last chunk: when the budget remainder became a smaller
	 * final buffer, every per-chunk figure uses its own size; the
	 * expected CRC of the partial chunk is the CRC of the matching
	 * prefix of the fill pattern */
	const bool hasPartial = !bufferSizes.empty()
			&& bufferSizes.back() < (size_t) chunkBytes;
	const uint32_t partialCrc = hasPartial
			? crc32::compute(reference.data(), bufferSizes.back()) : 0;

	out << "Running Bench test on:" << deviceName << std::endl;

	const size_t chunkCount = buffers.size();
	// parallel <= 1 keeps the sequential one-chunk-at-a-time behaviour,
	// parallel > 1 spreads the chunks over one worker per CPU core
	int workers = parallel <= 1 ? 1
			: (int) std::min<size_t>((size_t) parallel, chunkCount);
	if (workers > 1)
		out << "Parallel chunk mode: " << workers
				<< " workers (one chunk per CPU core)" << std::endl;
	std::atomic<bool> stopped(false);
	std::atomic<size_t> failedChunks(0);
	std::atomic<size_t> chunksDone(0);
	/** shared chunk counter: parallel workers pull the next chunk from
	 * it instead of owning a fixed contiguous range, so the load stays
	 * balanced down to the very last chunk */
	std::atomic<size_t> nextChunk(0);
	/** best chunk speed of this run and the slow-chunk diagnostic budget:
	 * a chunk running at a quarter of the best speed so far gets one
	 * diagnostic line with the free-memory figures and its wall time,
	 * three per run at most */
	std::atomic<double> bestSpeed(0);
	std::atomic<int> slowLogged(0);
	std::mutex outMutex;
	/** address ranges of the failing chunks, clustered at the end */
	std::vector<failcluster::Range> failRanges;

	auto runWorker = [&]() {
		// the context must be current on every thread that launches;
		// worker threads push it themselves
		if (g_cuda.cuCtxPushCurrent)
			g_cuda.cuCtxPushCurrent(ctx);
		// per worker stream: the launches and timing events of one
		// worker stay on their own stream, so parallel workers do not
		// serialise behind each other
		CUstream stream = NULL;
		g_cuda.cuStreamCreate(&stream, 0);
		// per worker timing events
		CUevent evStart = NULL, evEnd = NULL;
		g_cuda.cuEventCreate(&evStart, 0);
		g_cuda.cuEventCreate(&evEnd, 0);
		/** pull chunks from the shared counter until they run out: a
		 * worker that draws slow chunks cannot slow the others down, and
		 * no worker is left with a long tail alone (the old contiguous
		 * range split made 3+ workers crawl over the last chunks) */
		while (!stopped.load()) {
			const size_t b = nextChunk.fetch_add(1);
			if (b >= chunkCount)
				break;
			const int nr = (int) b;
			const int memStart = (int) (b * chunkMB);
			/** wall time of the whole chunk window (fill + readback +
			 * CRC): the slow-chunk diagnostic separates GPU time from
			 * host time */
			const std::chrono::steady_clock::time_point chunkStart =
					std::chrono::steady_clock::now();
			CUdeviceptr dptr = buffers[b];
			/** per-chunk size: the last buffer is the smaller one when
			 * the budget remainder was allocated as an uneven final
			 * chunk */
			const size_t csz = (hasPartial && b + 1 == chunkCount)
					? partialBufSize : (size_t) chunkBytes;
			const int cvecs = (int) (csz / 16);
			const int cwords = (int) (csz / 4);
			const size_t cszMB = csz >> 20;
			const uint32_t chunkExpectedCrc =
					(csz != (size_t) chunkBytes) ? partialCrc : expectedCrc;
			const unsigned cgrid =
					(unsigned) ((cvecs + BLOCK_SIZE - 1) / BLOCK_SIZE);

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

			// kernel parameters: destination pointer + element count
			int n = cvecs;
			void *args[2] = { &dptr, &n };

			CUresult err = 0;
			bool timingOk = true;
			double totalMs = 0;
			if (stress) {
				// stress mode: one untimed fill per chunk per pass; the
				// synchronous readback below is stream ordered after it,
				// so no events and no warmup are needed and the GPU stays
				// as busy as possible
				err = g_cuda.cuLaunchKernel(function, cgrid, 1, 1, BLOCK_SIZE,
						1, 1, 0, stream, args, NULL);
				timingOk = (err == 0);
			} else {
				// warmup
				err = g_cuda.cuLaunchKernel(function, cgrid, 1, 1, BLOCK_SIZE,
						1, 1, 0, stream, args, NULL);
				if (err == 0) {
					g_cuda.cuEventRecord(evStart, stream);
					g_cuda.cuLaunchKernel(function, cgrid, 1, 1, BLOCK_SIZE,
							1, 1, 0, stream, args, NULL);
					g_cuda.cuEventRecord(evEnd, stream);
					g_cuda.cuEventSynchronize(evEnd);
				}

				// timed runs
				timingOk = (err == 0);
				for (int i = 0; i < repeats && timingOk; i++) {
					g_cuda.cuEventRecord(evStart, stream);
					err = g_cuda.cuLaunchKernel(function, cgrid, 1, 1, BLOCK_SIZE,
							1, 1, 0, stream, args, NULL);
					if (err != 0) {
						timingOk = false;
						break;
					}
					g_cuda.cuEventRecord(evEnd, stream);
					if (g_cuda.cuEventSynchronize(evEnd) != 0) {
						timingOk = false;
						break;
					}
					float ms = 0;
					g_cuda.cuEventElapsedTime(&ms, evStart, evEnd);
					totalMs += ms;
				}
			}

			// read the whole chunk back to the host
			bool readOk = false;
			std::vector<unsigned char> readback;
			if (timingOk) {
				readback.assign(csz, 0);
				err = g_cuda.cuMemcpyDtoH(readback.data(), dptr, csz);
				readOk = (err == 0);
			}

			// crc + artifact check of the read back content
			uint32_t crc = 0;
			size_t artifacts = 0;
			size_t firstBadWord = 0;
			if (readOk) {
				crc = crc32::compute(readback.data(), csz);
				const unsigned int *words = (const unsigned int *) readback.data();
				for (int w = 0; w < cwords; w++) {
					if (words[w] != (unsigned int) FILL_VALUE) {
						if (artifacts == 0)
							firstBadWord = w;
						artifacts++;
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
			 * RAM everywhere and the free VRAM (cuMemGetInfo, the worker
			 * context is current). An over-allocating run shows up as a
			 * shrinking free-VRAM column; the slow tail as a low speed
			 * next to plenty of free memory */
			const unsigned long long ramAvail = hostAvailBytes();
			unsigned long long vramFree = 0;
			bool haveVram = false;
			if (g_cuda.cuMemGetInfo) {
				size_t fr = 0, tot = 0;
				haveVram = g_cuda.cuMemGetInfo(&fr, &tot) == 0 && tot > 0;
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
						<< memStart << "-" << (memStart + cszMB)
						<< ")MB";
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
				if (b < addrRanges.size())
					out << "addr:0x" << std::hex << addrRanges[b].first
							<< "-0x" << addrRanges[b].second << std::dec
							<< " ";
				if (!timingOk)
					out << "error:cu result " << err << " ";
				else if (!readOk)
					out << "error:cuMemcpyDtoH failed ";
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
				if (b < addrRanges.size()) {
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
					done.error = "cu result " + std::to_string(err);
				else if (!readOk)
					done.error = "cuMemcpyDtoH failed";
				observer(done);
			}

			chunksDone++;
		}
		if (evStart)
			g_cuda.cuEventDestroy(evStart);
		if (evEnd)
			g_cuda.cuEventDestroy(evEnd);
		if (stream)
			g_cuda.cuStreamDestroy(stream);
		if (g_cuda.cuCtxPopCurrent) {
			CUcontext dummy = NULL;
			g_cuda.cuCtxPopCurrent(&dummy);
		}
	};

	if (stress) {
		// stress mode: the whole chunk sweep cycles until the observer
		// requests a stop, the continuous load a memory stresser applies
		size_t pass = 0;
		do {
			pass++;
			nextChunk = 0; /** every pass sweeps all chunks again */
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

	// cleanup
	for (size_t b = 0; b < buffers.size(); b++)
		g_cuda.cuMemFree(buffers[b]);
	g_cuda.cuModuleUnload(module);
	g_cuda.cuCtxDestroy(ctx);

	// VRAM diagnostics: cluster the failing chunks by their address
	// range, then one last NVML reading (the stress test can push the
	// memory temperature up, the two readings show that)
	if (failedChunks.load() > 0 && !failRanges.empty()) {
		std::lock_guard<std::mutex> lk(outMutex);
		failcluster::report(out, failcluster::merge(failRanges), "", true);
	}
	nvmlReport(out, deviceIdx, "at end");

	if (stopped) {
		if (stress)
			out << "STOPPED (user requested stop): " << chunksDone.load()
					<< " chunk(s) verified, " << failedChunks.load()
					<< " error(s)" << std::endl;
		else
			out << "STOPPED (user requested stop) after "
					<< chunksDone.load() << " chunk(s)" << std::endl;
		/** a stress run that found errors stays FAILED even when stopped */
		return stress && failedChunks > 0 ? 1 : 2;
	}

	if (failedChunks == 0) {
		out << "RESULT: OK (" << buffers.size() << " chunks verified, crc:"
				<< toHex(expectedCrc);
		/** the uneven final chunk verifies against the CRC of its own
		 * prefix, not the full chunk CRC */
		if (hasPartial)
			out << ", last chunk " << partialBufSize / (1ull << 20)
					<< " MB crc:" << toHex(partialCrc);
		out << ")" << std::endl;
		return 0;
	}
	out << "RESULT: FAILED (" << failedChunks << "/" << buffers.size()
			<< " chunks with crc/error/artifact problems)" << std::endl;
	return 1;
}

}