// ---------------------------------------------------------------------------
// poclmembench WinGUI - ROCm (AMD GPU) memory benchmark backend
//
// Compiled on top of the HIP runtime API. This file must be compiled with
// hipcc when the backend is enabled (-DPOCLENGBENCH_ENABLE_ROCM=ON), without
// the SDK it falls back to stubs that report "not available".
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "RocmBackend.hpp"
#include "Crc32.hpp"

#ifdef POCLENGBENCH_ENABLE_ROCM

#include <atomic>
#include <mutex>
#include <thread>
#include <hip/hip_runtime.h>

namespace {

/** value written by the fill kernel: every 32 bit word of the buffer = 125 */
const int FILL_VALUE = 125;
const unsigned BLOCK_SIZE = 256;

// make_int4() writes all four components explicitly. A bare (int4)125 cast is
// not portable here - on CUDA it lowers to {125,0,0,0} instead of broadcasting,
// which would not match the host reference (every word = 125). make_int4()
// guarantees the same content as the OpenCL and Vulkan kernels.
__global__ void membench_fill(int4 *dst, int n) {
	int no = blockIdx.x * blockDim.x + threadIdx.x;
	if (no < n)
		dst[no] = make_int4(125, 125, 125, 125);
}

std::string toHex(uint32_t value) {
	std::ostringstream os;
	os << "0x" << std::hex << std::setw(8) << std::setfill('0') << value;
	return os.str();
}

}

// ---------------------------------------------------------------------------
namespace rocmBackend {

bool compiledIn() {
	return true;
}

bool available() {
	int count = 0;
	if (hipGetDeviceCount(&count) != hipSuccess)
		return false;
	return count > 0;
}

std::vector<BackendDeviceInfo> enumerate() {
	std::vector<BackendDeviceInfo> list;
	int count = 0;
	if (hipGetDeviceCount(&count) != hipSuccess)
		return list;
	for (int i = 0; i < count; i++) {
		hipDeviceProp_t prop;
		if (hipGetDeviceProperties(&prop, i) != hipSuccess)
			continue;
		BackendDeviceInfo info;
		info.name = prop.name;
		info.vendor = "Advanced Micro Devices (ROCm/HIP)";
		info.globalMem = (unsigned long long) prop.totalGlobalMem;
		info.isGpu = true;
		info.kind = BACKEND_ROCM;
		list.push_back(info);
	}
	return list;
}

int run(int deviceIdx, int chunkMB, int repeats, std::ostream &out,
		const ChunkObserver &observer, int maxChunks, int parallel) {
	if (chunkMB <= 0 || repeats <= 0) {
		out << "FAILED (invalid chunk size or repeats)" << std::endl;
		return 1;
	}
	int count = 0;
	if (hipGetDeviceCount(&count) != hipSuccess || deviceIdx < 0
			|| deviceIdx >= count) {
		out << "FAILED (ROCm device " << deviceIdx << " not found)" << std::endl;
		return 1;
	}
	if (hipSetDevice(deviceIdx) != hipSuccess) {
		out << "FAILED (hipSetDevice)" << std::endl;
		return 1;
	}

	hipDeviceProp_t prop;
	hipGetDeviceProperties(&prop, deviceIdx);
	size_t totalMem = (size_t) prop.totalGlobalMem;

	// allocate chunks until the device memory is used up
	const unsigned long long chunkBytes =
			(unsigned long long) chunkMB * 1024ull * 1024ull;
	unsigned long long chunkLimit = totalMem / (chunkBytes - 1);
	if (maxChunks > 0 && (unsigned long long) maxChunks < chunkLimit)
		chunkLimit = (unsigned long long) maxChunks;
	std::vector<void *> buffers;
	for (unsigned long long i = 0; i < chunkLimit; i++) {
		void *p = NULL;
		if (hipMalloc(&p, (size_t) chunkBytes) == hipSuccess) {
			buffers.push_back(p);
		} else {
			out << "Problem !!! allocation failed after " << buffers.size()
					<< " chunk(s)" << std::endl;
			break;
		}
	}
	if (buffers.empty()) {
		out << "FAILED (no buffers allocated)" << std::endl;
		return 1;
	}
	out << "allocated " << buffers.size() * chunkBytes << " bytes "
			<< std::fixed << std::setprecision(2)
			<< (double) (buffers.size() * chunkBytes) / (1024.0 * 1024.0 *
					1024.0) << " GB" << std::endl;

	const unsigned long long mSIZE = chunkBytes;
	const int wordCount = (int) (mSIZE / 4);      // number of int32 words
	const int vectorCount = (int) (mSIZE / 16);   // number of int4 vectors

	// host side reference content (every int32 word = 125, exactly what the
	// kernel's make_int4(125,125,125,125) writes) and expected CRC
	std::vector<unsigned int> reference((size_t) wordCount, FILL_VALUE);
	uint32_t expectedCrc = crc32::compute(reference.data(), (size_t) mSIZE);

	out << "Running Bench test on:" << prop.name << std::endl;

	const unsigned grid =
			(unsigned) ((vectorCount + BLOCK_SIZE - 1) / BLOCK_SIZE);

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
	std::mutex outMutex;

	auto runRange = [&](size_t begin, size_t end) {
		// per worker stream: the launches and timing events of one
		// worker stay on their own stream, so parallel workers do not
		// serialise behind each other
		hipStream_t stream = 0;
		hipStreamCreate(&stream);
		// per worker timing events and read back buffer
		hipEvent_t evStart, evEnd;
		hipEventCreate(&evStart);
		hipEventCreate(&evEnd);
		std::vector<unsigned char> readback((size_t) mSIZE, 0);
		for (size_t b = begin; b < end && !stopped.load(); b++) {
			const int nr = (int) b;
			const int memStart = (int) (b * chunkMB);
			int4 *dptr = (int4 *) buffers[b];

			if (observer) {
				ChunkResult started;
				started.index = nr;
				started.startMB = memStart;
				started.endMB = memStart + chunkMB;
				started.phase = CHUNK_STARTED;
				if (!observer(started)) { /** Stop button was pressed */
					stopped = true;
					break;
				}
			}

			// warmup
			hipError_t err = hipLaunchKernelGGL(membench_fill, dim3(grid),
					dim3(BLOCK_SIZE), 0, stream, dptr, vectorCount);
			if (err == hipSuccess)
				err = hipDeviceSynchronize();

			// timed runs
			bool timingOk = (err == hipSuccess);
			double totalMs = 0;
			for (int i = 0; i < repeats && timingOk; i++) {
				hipEventRecord(evStart, stream);
				err = hipLaunchKernelGGL(membench_fill, dim3(grid), dim3(BLOCK_SIZE),
						0, stream, dptr, vectorCount);
				if (err != hipSuccess) {
					timingOk = false;
					break;
				}
				hipEventRecord(evEnd, stream);
				if (hipEventSynchronize(evEnd) != hipSuccess) {
					timingOk = false;
					break;
				}
				float ms = 0;
				hipEventElapsedTime(&ms, evStart, evEnd);
				totalMs += ms;
			}

			// read the whole chunk back to the host
			bool readOk = false;
			if (timingOk) {
				err = hipMemcpy(readback.data(), dptr, (size_t) mSIZE,
						hipMemcpyDeviceToHost);
				readOk = (err == hipSuccess);
			}

			// crc + artifact check of the read back content
			uint32_t crc = 0;
			size_t artifacts = 0;
			size_t firstBadWord = 0;
			if (readOk) {
				crc = crc32::compute(readback.data(), (size_t) mSIZE);
				const int *words = (const int *) readback.data();
				for (int w = 0; w < wordCount; w++) {
					if (words[w] != FILL_VALUE) {
						if (artifacts == 0)
							firstBadWord = w;
						artifacts++;
					}
				}
			}

			double avgMs = totalMs / repeats;
			bool ok = timingOk && readOk && artifacts == 0 && crc == expectedCrc;

			{
				std::lock_guard<std::mutex> lk(outMutex);
				out << "Chunk: " << std::setw(3) << nr << " (" << std::setw(4)
						<< memStart << "-" << (memStart + chunkMB)
						<< ")MB";
			out << " Speed: ";
			if (timingOk && avgMs > 0)
				out << std::fixed << std::setprecision(2) << mSIZE / avgMs
						/ pow(2, 20) << " GByte/s ";
			else
				out << "n/a ";
			out << "crc:" << toHex(crc) << " ";
			if (!timingOk)
				out << "error:hip " << (int) err << " ";
			if (timingOk && !readOk)
				out << "error:hipMemcpy failed ";
			if (artifacts > 0)
				out << "artifacts:" << artifacts << "(first@" << firstBadWord << ") ";
			if (readOk && crc != expectedCrc)
				out << "crc_mismatch(expected:" << toHex(expectedCrc) << ") ";
				out << (ok ? "OK" : "FAILED") << std::endl;
			}

			if (!ok)
				failedChunks++;

			if (observer) {
				ChunkResult done;
				done.phase = CHUNK_DONE;
				done.index = nr;
				done.startMB = memStart;
				done.endMB = memStart + chunkMB;
				done.speedGbs = (timingOk && avgMs > 0) ? mSIZE / avgMs / pow(2, 20)
						: 0;
				done.ok = ok;
				done.crc = crc;
				done.expectedCrc = expectedCrc;
				done.artifacts = artifacts;
				done.firstBadWord = firstBadWord;
				if (!timingOk)
					done.error = "hip error " + std::to_string((int) err);
				else if (!readOk)
					done.error = "hipMemcpy failed";
				observer(done);
			}

			chunksDone++;
		}
		hipEventDestroy(evStart);
		hipEventDestroy(evEnd);
		hipStreamDestroy(stream);
	};

	if (workers <= 1) {
		runRange(0, chunkCount);
	} else {
		std::vector<std::thread> threads;
		for (int t = 0; t < workers; t++) {
			size_t begin = chunkCount * (size_t) t / (size_t) workers;
			size_t end = chunkCount * (size_t) (t + 1) / (size_t) workers;
			if (begin == end)
				continue;
			threads.push_back(std::thread(runRange, begin, end));
		}
		for (size_t t = 0; t < threads.size(); t++)
			threads[t].join();
	}

	// cleanup
	for (size_t b = 0; b < buffers.size(); b++)
		hipFree(buffers[b]);

	if (stopped) {
		out << "STOPPED (user requested stop) after " << chunksDone.load()
				<< " chunk(s)" << std::endl;
		return 2;
	}

	if (failedChunks == 0) {
		out << "RESULT: OK (" << buffers.size() << " chunks verified, crc:"
				<< toHex(expectedCrc) << ")" << std::endl;
		return 0;
	}
	out << "RESULT: FAILED (" << failedChunks << "/" << buffers.size()
			<< " chunks with crc/error/artifact problems)" << std::endl;
	return 1;
}

}

#else // !POCLENGBENCH_ENABLE_ROCM - stub when built without the HIP SDK

namespace rocmBackend {

bool compiledIn() {
	return false;
}

bool available() {
	return false;
}

std::vector<BackendDeviceInfo> enumerate() {
	return std::vector<BackendDeviceInfo>();
}

int run(int device, int chunkMB, int repeats, std::ostream &out,
		const ChunkObserver &observer, int maxChunks, int parallel) {
	(void) device;
	(void) chunkMB;
	(void) repeats;
	(void) observer;
	(void) maxChunks;
	(void) parallel;
	out << "FAILED (ROCm backend is not included in this build,"
			" configure with -DPOCLENGBENCH_ENABLE_ROCM=ON and the HIP SDK)"
			<< std::endl;
	return 1;
}

}

#endif // POCLENGBENCH_ENABLE_ROCM