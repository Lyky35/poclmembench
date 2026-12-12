#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <thread>
#include <iomanip>
#include <fstream>
#include <stdexcept>
#include <string>
#include <regex>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <vector>
#include "OclEngine.hpp"
#include "Crc32.hpp"
#include "DxgiVram.hpp"
#include "FailCluster.hpp"
#include "VramPolicy.hpp"

namespace {

// value written by the membench_write kernel: dst[no] = (int4)125
const cl_int FILL_VALUE = 125;

const char* clErrorName(cl_int err) {
	switch (err) {
	case CL_SUCCESS: return "CL_SUCCESS";
	case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
	case CL_DEVICE_NOT_AVAILABLE: return "CL_DEVICE_NOT_AVAILABLE";
	case CL_COMPILER_NOT_AVAILABLE: return "CL_COMPILER_NOT_AVAILABLE";
	case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
	case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
	case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
	case CL_PROFILING_INFO_NOT_AVAILABLE: return "CL_PROFILING_INFO_NOT_AVAILABLE";
	case CL_MEM_COPY_OVERLAP: return "CL_MEM_COPY_OVERLAP";
	case CL_IMAGE_FORMAT_MISMATCH: return "CL_IMAGE_FORMAT_MISMATCH";
	case CL_IMAGE_FORMAT_NOT_SUPPORTED: return "CL_IMAGE_FORMAT_NOT_SUPPORTED";
	case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
	case CL_MAP_FAILURE: return "CL_MAP_FAILURE";
	case CL_MISALIGNED_SUB_BUFFER_OFFSET: return "CL_MISALIGNED_SUB_BUFFER_OFFSET";
	case CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST: return "CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST";
	case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
	case CL_INVALID_DEVICE_TYPE: return "CL_INVALID_DEVICE_TYPE";
	case CL_INVALID_PLATFORM: return "CL_INVALID_PLATFORM";
	case CL_INVALID_DEVICE: return "CL_INVALID_DEVICE";
	case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
	case CL_INVALID_QUEUE_PROPERTIES: return "CL_INVALID_QUEUE_PROPERTIES";
	case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
	case CL_INVALID_HOST_PTR: return "CL_INVALID_HOST_PTR";
	case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
	case CL_INVALID_IMAGE_FORMAT_DESCRIPTOR: return "CL_INVALID_IMAGE_FORMAT_DESCRIPTOR";
	case CL_INVALID_IMAGE_SIZE: return "CL_INVALID_IMAGE_SIZE";
	case CL_INVALID_PROGRAM: return "CL_INVALID_PROGRAM";
	case CL_INVALID_PROGRAM_EXECUTABLE: return "CL_INVALID_PROGRAM_EXECUTABLE";
	case CL_INVALID_KERNEL_NAME: return "CL_INVALID_KERNEL_NAME";
	case CL_INVALID_KERNEL_DEFINITION: return "CL_INVALID_KERNEL_DEFINITION";
	case CL_INVALID_KERNEL: return "CL_INVALID_KERNEL";
	case CL_INVALID_ARG_INDEX: return "CL_INVALID_ARG_INDEX";
	case CL_INVALID_ARG_VALUE: return "CL_INVALID_ARG_VALUE";
	case CL_INVALID_ARG_SIZE: return "CL_INVALID_ARG_SIZE";
	case CL_INVALID_KERNEL_ARGS: return "CL_INVALID_KERNEL_ARGS";
	case CL_INVALID_WORK_DIMENSION: return "CL_INVALID_WORK_DIMENSION";
	case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
	case CL_INVALID_WORK_ITEM_SIZE: return "CL_INVALID_WORK_ITEM_SIZE";
	case CL_INVALID_GLOBAL_OFFSET: return "CL_INVALID_GLOBAL_OFFSET";
	case CL_INVALID_EVENT_WAIT_LIST: return "CL_INVALID_EVENT_WAIT_LIST";
	case CL_INVALID_GLOBAL_WORK_SIZE: return "CL_INVALID_GLOBAL_WORK_SIZE";
	case CL_INVALID_BUFFER_SIZE: return "CL_INVALID_BUFFER_SIZE";
	default: return "CL_UNKNOWN_ERROR";
	}
}

std::string toHex(uint32_t value) {
	std::ostringstream os;
	os << "0x" << std::hex << std::setw(8) << std::setfill('0') << value;
	return os.str();
}

/**
 * Result of the crc/error/artifact verification of one chunk.
 */
struct ChunkCheck {
	cl_int err;
	const char* step;
	bool readOk;
	uint32_t crc;
	uint32_t expectedCrc;
	size_t artifacts;
	size_t firstBadWord;

	ChunkCheck() :
			err(CL_SUCCESS), step(""), readOk(false), crc(0), expectedCrc(0),
			artifacts(0), firstBadWord(0) {
	}

	bool ok() const {
		return err == CL_SUCCESS && readOk && artifacts == 0
				&& crc == expectedCrc;
	}
};

}
// -------------------------------------------------------------------------------
OclEngine::OclEngine(int platformNr, int deviceNr, std::ostream &output) : checksFailed(false),
		allocErrors(0), out(output) {

	std::vector<cl::Platform> platforms;
	std::vector<cl::Device> devices;

	cl::Platform::get(&platforms);
	if (platforms.size() == 0) {
		throw std::runtime_error("No OpenCL Platforms found");
	}

	if (platformNr != -1) { //selected platform
		if ((int) platforms.size() < (platformNr - 1)) {
			throw std::runtime_error("Platform nr:" + std::to_string(platformNr) + " not found");
		} else {
			platform = platforms.at(platformNr);
		}
	} else { //take first
		platform = platforms.front();
	}

	platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);
	if (devices.size() == 0) {
		throw std::runtime_error("No OpenCL Devices found");
	}

	if (deviceNr != -1) { //selected device
		if ((int) devices.size() < deviceNr - 1) {
			throw std::runtime_error("Device nr:" + std::to_string(deviceNr) + " not found");
		} else {
			device = devices.at(deviceNr);
		}
	} else { //take first
		device = devices.front();
	}

	context = cl::Context(device);
}
// -------------------------------------------------------------------------------
void OclEngine::clinfo(std::ostream &info) {
	std::vector<cl::Platform> platforms;
	cl::Platform::get(&platforms);
	int pNum = 0;
	for (auto &p : platforms) {
		std::string platver = p.getInfo<CL_PLATFORM_VERSION>();
		std::string platname = p.getInfo<CL_PLATFORM_NAME>();
		std::string platvend = p.getInfo<CL_PLATFORM_VENDOR>();
		info << "[" << pNum++ << "] Platform name: " << platname << " vendor:" << platvend << " version:" << platver;
		if (p == this->platform)
			info << "\033[1;32m <-- selected \033[0m";
		info << std::endl;
		std::vector<cl::Device> devices;
		p.getDevices(CL_DEVICE_TYPE_ALL, &devices);
		int dNum = 0;
		for (auto &device : devices) {
			info << "\t[" << dNum++ << "] Device Name: " << device.getInfo<CL_DEVICE_NAME>();
			if (device == this->device)
				info << "\033[1;32m <-- selected \033[0m";
			info << std::endl;
			info << "\t       Type: " << device.getInfo<CL_DEVICE_TYPE>();
			info << " (GPU: " << CL_DEVICE_TYPE_GPU << ", CPU: " << CL_DEVICE_TYPE_CPU << ")" << std::endl;
			info << "\t       Vendor: " << device.getInfo<CL_DEVICE_VENDOR>() << std::endl;
			info << "\t       Max Compute Units: " << device.getInfo<CL_DEVICE_MAX_COMPUTE_UNITS>() << std::endl;
			info << "\t       Global Memory: " << device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>() << std::endl;
			info << "\t       Max Clock Frequency: " << device.getInfo<CL_DEVICE_MAX_CLOCK_FREQUENCY>() << std::endl;
			info << "\t       Max Alloc. Memory: " << device.getInfo<CL_DEVICE_MAX_MEM_ALLOC_SIZE>() << std::endl;
			info << "\t       Local Memory: " << device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>() << std::endl;
			info << "\t       Available: " << device.getInfo< CL_DEVICE_AVAILABLE>() << std::endl;
		}
	}

}
// -------------------------------------------------------------------------------
int OclEngine::RunBench1(const std::string& function, int size,
		const int repeats, const int parallel, const int stress) {
	checksFailed = false;
	allocErrors = 0;

	if (size <= 0 || repeats <= 0) {
		out << "FAILED (invalid size or repeats)" << std::endl;
		checksFailed = true;
		return 1;
	}

	/** the device caps the size of a single buffer through
	 * CL_DEVICE_MAX_MEM_ALLOC_SIZE; a chunk beyond that fails with
	 * CL_INVALID_BUFFER_SIZE, so clamp to the largest size the device
	 * accepts and say so instead of failing the whole run */
	cl_ulong maxAlloc = device.getInfo<CL_DEVICE_MAX_MEM_ALLOC_SIZE>();
	if (maxAlloc > 0 && (cl_ulong) size * (1UL << 20) > maxAlloc) {
		int maxMB = (int) (maxAlloc >> 20);
		out << "Chunk size " << size << " MB exceeds the device maximum "
				<< "buffer size (" << maxMB << " MB), clamping to "
				<< maxMB << " MB" << std::endl;
		size = maxMB;
	}

	cl::Program prg = CreateProgram(); //throws when the kernel source fails to build

	if (AllocBuffers(size) == 0) {
		out << "FAILED (no buffers allocated)" << std::endl;
		checksFailed = true;
		return 1;
	}

	/** 64 bit on purpose: on Windows "unsigned long" is only 32 bit, so
	 * size * 2^20 overflowed to zero at 4096 MB chunks (and beyond),
	 * which crashed the run with a divide by zero in the chunk math */
	const uint64_t mSIZE = (uint64_t) size * (1ull << 20);
	const size_t wordCount = (size_t) (mSIZE / sizeof(cl_int));

	out << "Running Bench test on:" << device.getInfo<CL_DEVICE_NAME>() << std::endl;
	/**
	 * OpenCL exposes neither device addresses nor free VRAM through its
	 * API, so unlike CUDA/ROCm/Vulkan there is no per-chunk address range
	 * to log and no "VRAM in use" figure to report. Say so, so the missing
	 * addresses read as a platform limit and not as a bug: failing chunks
	 * are still clustered by their MB offsets.
	 */
	out << "VRAM: OpenCL reports no free-memory or device-address API; the"
			" VRAM diagnostics cluster failing chunks by MB offsets"
			<< std::endl;
	if (stress)
		out << "stress test: continuous fill+verify passes until stopped"
				<< std::endl;

	cl_int err = CL_SUCCESS;
	cl::Kernel kernel(prg, function.c_str(), &err);
	if (err != CL_SUCCESS) {
		out << "FAILED (kernel " << function << ": " << clErrorName(err) << ")" << std::endl;
		checksFailed = true;
		return 1;
	}

	cl::CommandQueue queue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
	if (err != CL_SUCCESS) {
		out << "FAILED (command queue: " << clErrorName(err) << ")" << std::endl;
		checksFailed = true;
		return 1;
	}

	//host side reference content, the expected CRC of every chunk
	std::vector<cl_int> host(wordCount, FILL_VALUE);
	uint32_t expectedCrc = crc32::compute(host.data(), mSIZE);
	/** uneven last chunk: when the budget remainder was allocated as a
	 * smaller final buffer, every per-chunk figure below uses its own
	 * size; the expected CRC of the partial chunk is the CRC of the
	 * matching prefix of the fill pattern */
	const size_t lastBufSize = buffers.empty() ? 0
			: (size_t) buffers.back().getInfo<CL_MEM_SIZE>();
	const bool hasPartial = lastBufSize > 0 && lastBufSize < mSIZE;
	const uint32_t partialCrc = hasPartial
			? crc32::compute(host.data(), lastBufSize) : 0;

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
	/** MB ranges of the failing chunks, clustered at the end (OpenCL has
	 * no device address API, the other backends cluster by address) */
	std::vector<failcluster::Range> failRanges;

	auto runWorker = [&]() {
		// per worker kernel clone and readback buffer
		cl_int kerr = CL_SUCCESS;
		cl::Kernel kernel(prg, function.c_str(), &kerr);
		std::vector<cl_int> readback(wordCount, FILL_VALUE);
		if (kerr != CL_SUCCESS) {
			failedChunks++;
			std::lock_guard<std::mutex> lk(outMutex);
			out << "FAILED (kernel clone: " << clErrorName(kerr) << ")"
					<< std::endl;
			return;
		}
		// own command queue per worker, so the chunks really run in
		// parallel on the device instead of sharing one queue
		cl_int qerr = CL_SUCCESS;
		cl::CommandQueue wqueue(context, device, CL_QUEUE_PROFILING_ENABLE,
				&qerr);
		if (qerr != CL_SUCCESS) {
			failedChunks++;
			std::lock_guard<std::mutex> lk(outMutex);
			out << "FAILED (worker command queue: " << clErrorName(qerr) << ")"
					<< std::endl;
			return;
		}
		/** pull chunks from the shared counter until they run out: a
		 * worker that draws slow chunks cannot slow the others down, and
		 * no worker is left with a long tail alone (the old contiguous
		 * range split made 3+ workers crawl over the last chunks) */
		while (!stopped.load()) {
			const size_t b = nextChunk.fetch_add(1);
			if (b >= chunkCount)
				break;
			const int nr = (int) b;
			const int memStart = (int) (b * (uint64_t) size);
			/** wall time of the whole chunk window (fill + readback +
			 * CRC): the slow-chunk diagnostic separates GPU time from
			 * host time */
			const std::chrono::steady_clock::time_point chunkStart =
					std::chrono::steady_clock::now();
			ChunkCheck chk;
			/** per-chunk size: the last buffer is the smaller one when
			 * the budget remainder was allocated as an uneven final
			 * chunk */
			const size_t csz = (hasPartial && b + 1 == chunkCount)
					? lastBufSize : mSIZE;
			const size_t cvecs = csz / 16;
			const size_t cwords = csz / 4;
			const size_t cszMB = csz >> 20;
			chk.expectedCrc = (csz != mSIZE) ? partialCrc : expectedCrc;

			// stress mode prints the chunk line only on failure (below),
			// the quiet passes would flood the log
			if (!stress) {
				std::lock_guard<std::mutex> lk(outMutex);
				out << "Chunk: " << std::setw(3) << nr;
				out << " (" << std::setw(4) << memStart << "-" << std::setw(4)
						<< (memStart + cszMB) << ")MB";
			}

			if (chunkObserver) {
				ChunkResult started;
				started.index = nr;
				started.startMB = memStart;
				started.endMB = memStart + cszMB;
				started.phase = CHUNK_STARTED;
				if (!chunkObserver(started)) { /** Stop button was pressed */
					stopped = true;
					break;
				}
			}

			chk.err = kernel.setArg(0, buffers[b]);
		chk.step = "setArg";

			cl::Event myEvent;
			double tick2 = 0;
			if (stress) {
				// stress mode: one untimed fill per chunk per pass; the
				// blocking readback below is queue ordered after it, so
				// no events and no warmup are needed
				if (chk.err == CL_SUCCESS) {
					chk.err = wqueue.enqueueNDRangeKernel(kernel, cl::NDRange(0), cl::NDRange(cvecs));
					chk.step = "enqueueNDRangeKernel";
				}
			} else {
				// warmup
				if (chk.err == CL_SUCCESS) {
					chk.err = wqueue.enqueueNDRangeKernel(kernel, cl::NDRange(0), cl::NDRange(cvecs));
					chk.step = "warmup enqueueNDRangeKernel";
				}

				for (int i = 0; i < repeats && chk.err == CL_SUCCESS; i++) { // repeat loop (for each buffer)
					chk.err = wqueue.enqueueNDRangeKernel(kernel, cl::NDRange(0), cl::NDRange(cvecs), cl::NullRange, NULL, &myEvent);
					chk.step = "enqueueNDRangeKernel";
					if (chk.err != CL_SUCCESS)
						break;
					chk.err = myEvent.wait();
					chk.step = "event wait";
					if (chk.err != CL_SUCCESS)
						break;
					cl_int startErr = CL_SUCCESS;
					cl_int endErr = CL_SUCCESS;
					cl_ulong tStart = myEvent.getProfilingInfo<CL_PROFILING_COMMAND_START>(&startErr);
					cl_ulong tEnd = myEvent.getProfilingInfo<CL_PROFILING_COMMAND_END>(&endErr);
					if (startErr != CL_SUCCESS || endErr != CL_SUCCESS) {
						chk.err = (startErr != CL_SUCCESS) ? startErr : endErr;
						chk.step = "profiling info";
						break;
					}
					tick2 += (tEnd - tStart);
				}
			}

			//error check: read the whole chunk back to the host
			if (chk.err == CL_SUCCESS) {
				chk.err = wqueue.enqueueReadBuffer(buffers[b], CL_BLOCKING, 0, csz,
					readback.data());
				chk.step = "enqueueReadBuffer";
				chk.readOk = (chk.err == CL_SUCCESS);
			}

			//crc + artifact check of the read back content: the CRC runs
			//over the READBACK, not over the host reference (hashing the
			//reference always matched and made the check dead - the other
			//backends hash their readback too)
			if (chk.readOk) {
				chk.crc = crc32::compute(readback.data(), csz);
				const cl_int *words = readback.data();
				for (size_t w = 0; w < cwords; w++) {
					if (words[w] != FILL_VALUE) {
						if (chk.artifacts == 0)
							chk.firstBadWord = w;
						chk.artifacts++;
					}
				}
			}

			double avgMs = tick2 / pow(10, 6) / repeats;
			const double speedGbs =
					(chk.err == CL_SUCCESS && avgMs > 0)
							? csz / (double) avgMs / pow(2, 20) : 0;
			/** per chunk memory figure for the log line: the free host
			 * RAM everywhere. An over-allocating run shows up as a
			 * shrinking free-VRAM column on the backends that can query
			 * it; the slow tail as a low speed next to plenty of free
			 * memory (throttle or paged-out buffers, not the budget) */
			const unsigned long long ramAvail = hostAvailBytes();
			/** free dedicated VRAM: the DXGI budget the plan budgets
			 * over, re-queried per chunk - when it shrinks mid-run
			 * another process grabbed VRAM and the driver starts
			 * paging; 0 when DXGI is unavailable */
			unsigned long long vramBudget = dxgiDedicatedBudgetNow();
			const double prevBest = bestSpeed.load();
			if (speedGbs > prevBest)
				bestSpeed.store(speedGbs);
			const bool slowDiag = speedGbs > 0 && prevBest > 0
					&& speedGbs * 4 < prevBest
					&& slowLogged.fetch_add(1) < 3;
			// stress mode stays quiet on passing chunks: only failures and
			// the per pass summary reach the log
			if (!stress || !chk.ok()) {
				std::lock_guard<std::mutex> lk(outMutex);
				if (stress)
					out << "Chunk: " << std::setw(3) << nr << " ("
							<< std::setw(4) << memStart << "-"
							<< std::setw(4) << (memStart + cszMB) << ")MB";
				out << " Speed: ";
				if (speedGbs > 0)
					out << std::fixed << std::setprecision(2) << speedGbs << " GByte/s ";
				else
					out << "n/a ";
				if (chk.readOk)
					out << "crc:" << toHex(chk.crc) << " ";
				if (chk.err != CL_SUCCESS)
					out << "error:" << clErrorName(chk.err) << "@" << chk.step << " ";
				if (chk.artifacts > 0)
					out << "artifacts:" << chk.artifacts << "(first@" << chk.firstBadWord << ") ";
				if (chk.readOk && chk.crc != chk.expectedCrc)
					out << "crc_mismatch(expected:" << toHex(chk.expectedCrc) << ") ";
				out << (chk.ok() ? "OK" : "FAILED");
				out << " [free";
				if (vramBudget > 0)
					out << " vram:" << vramBudget / (1024ull * 1024ull)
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
				if (vramBudget > 0)
					out << " vram:" << vramBudget / (1024ull * 1024ull)
							<< " MB";
				out << " ram:" << ramAvail / (1024ull * 1024ull) << " MB, "
						<< chunksDone.load() + 1 << " chunk(s) done so far"
						<< std::endl;
			}

			if (!chk.ok()) {
				failedChunks++;
				/** the MB range of the failing chunk, clustered at the
				 * end of the run */
				std::lock_guard<std::mutex> lk(outMutex);
				failRanges.push_back(failcluster::Range(
						(unsigned long long) memStart,
						(unsigned long long) (memStart + cszMB)));
			}

			if (chunkObserver) {
				ChunkResult result;
				result.phase = CHUNK_DONE;
				result.index = nr;
				/** the same MB range as the CHUNK_STARTED notification
				 * (it used to be shifted one chunk back, so the done
				 * message described the wrong memory) */
				result.startMB = (size_t) memStart;
				result.endMB = (size_t) (memStart + cszMB);
				result.speedGbs = speedGbs;
				result.ok = chk.ok();
				result.crc = chk.crc;
				result.expectedCrc = chk.expectedCrc;
				result.artifacts = chk.artifacts;
				result.firstBadWord = chk.firstBadWord;
				if (chk.err != CL_SUCCESS)
					result.error = std::string(clErrorName(chk.err)) + "@" + chk.step;
				chunkObserver(result);
			}

			chunksDone++;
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

	if (failedChunks > 0)
		checksFailed = true;

	// VRAM diagnostics: cluster the failing chunks by their MB range
	// (OpenCL exposes no device addresses)
	if (failedChunks > 0 && !failRanges.empty()) {
		std::lock_guard<std::mutex> lk(outMutex);
		failcluster::report(out, failcluster::merge(failRanges), "MB",
				false);
	}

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

	err = queue.finish();
	if (err != CL_SUCCESS) {
		out << "FAILED (queue.finish: " << clErrorName(err) << ")" << std::endl;
		checksFailed = true;
	}

	if (!checksFailed) {
		out << "RESULT: OK (" << buffers.size() << " chunks verified, crc:"
				<< toHex(expectedCrc);
		if (allocErrors > 0)
			out << ", " << allocErrors << " chunk(s) skipped (allocation failed)";
		out << ")" << std::endl;
		return 0;
	}
	out << "RESULT: FAILED (";
	if (failedChunks > 0)
		out << failedChunks << "/" << buffers.size() << " chunks with crc/error/artifact problems";
	if (err != CL_SUCCESS)
		out << (failedChunks > 0 ? ", " : "") << "queue.finish:" << clErrorName(err);
	out << ")" << std::endl;
	return 1;
}
// -------------------------------------------------------------------------------
size_t OclEngine::AllocBuffers(int chunkSize) {
	/** 64 bit: on Windows "unsigned long" is 32 bit, chunkSize * 2^20
	 * overflowed to zero at 4096 MB and the chunk count below divided
	 * by zero - the crash on chunk sizes above 2048 MB */
	const uint64_t mSIZE = chunkSize > 0
			? (uint64_t) chunkSize * (1ull << 20) : 0;
	if (mSIZE == 0) {
		out << "Problem !!! invalid chunk size " << chunkSize << " MB"
				<< std::endl;
		return 0;
	}
	cl_ulong mGlobalMemSize = device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>();
	/** OpenCL has no free memory query, so the run budgets over the total
	 * and reserves the common headroom (total/8, minimum 256 MB). The
	 * fixed headroom is a guess though: on a card whose desktop already
	 * holds more than the guess the WDDM driver evicted and paged the
	 * chunks around and the last chunks crawled (VRAM at 99% before the
	 * tail). On Windows the real figure is available - DXGI reports the
	 * dedicated (LOCAL) segment budget the OS grants this process, and
	 * staying under it is what keeps the driver from paging - so the run
	 * fills the smaller of the headroom estimate and that budget. */
	cl_ulong headroom = vramHeadroomBytes(mGlobalMemSize);
	cl_ulong budgetMem =
			mGlobalMemSize > headroom ? mGlobalMemSize - headroom : 0;
	unsigned long long dxgiBudget = dxgiDedicatedBudget(mGlobalMemSize);
	cl_ulong fillMem = budgetMem;
	if (dxgiBudget > 0 && dxgiBudget < fillMem)
		fillMem = (cl_ulong) dxgiBudget;
	out << "VRAM: " << mGlobalMemSize / (1UL << 20) << " MB total, "
			<< headroom / (1UL << 20) << " MB headroom reserved";
	if (dxgiBudget > 0)
		out << ", dedicated-VRAM budget " << dxgiBudget / (1UL << 20)
				<< " MB (DXGI local segment)";
	else
		out << " (OpenCL reports no free memory)";
	out << ", filling " << fillMem / (1UL << 20) << " MB" << std::endl;
	if (fillMem == 0 || (cl_ulong) mSIZE > fillMem) {
		out << "Problem !!! chunk " << chunkSize << " MB does not fit into "
				<< "the fillable VRAM" << std::endl;
		return 0;
	}
	/** uneven last chunk: the shared plan formula (VramPolicy.hpp) turns
	 * the budget remainder into a smaller final buffer */
	unsigned long long partialPlan = 0;
	size_t chunkCount = vramPlanChunks(fillMem, mSIZE, &partialPlan);
	partialBufSize = (size_t) partialPlan;
	const size_t fullChunks =
			partialBufSize > 0 ? chunkCount - 1 : chunkCount;
	if (partialBufSize > 0)
		out << "last chunk: " << partialBufSize / (1UL << 20)
				<< " MB (budget remainder)" << std::endl;
	for (size_t i = 0; i < chunkCount; i++) {
		const size_t csz =
				(i == fullChunks) ? partialBufSize : (size_t) mSIZE;
//		out << "Allocating chunk: " << std::setw(3) << i;
		cl_int err = CL_SUCCESS;
		cl::Buffer memBuf(context, 0, csz, NULL, &err);
		if (err == CL_SUCCESS && memBuf() != NULL) {
			size_t check = memBuf.getInfo<CL_MEM_SIZE>();
			if (check == csz) {
				buffers.push_back(memBuf);
//				out << " ok: " << check << " bytes" << std::endl;
			} else {
				allocErrors++;
				out << "Problem !!! buffer reports " << check << " bytes" << std::endl;
			}
		} else {
			allocErrors++;
			out << "Problem !!! " << clErrorName(err) << std::endl;
		}
	}
	/** the real byte total: the partial final buffer is smaller than a
	 * full chunk, so the size sum replaces the chunk count times mSIZE */
	unsigned long long totalBytes = 0;
	for (size_t i = 0; i < buffers.size(); i++)
		totalBytes += buffers[i].getInfo<CL_MEM_SIZE>();
	out << "allocated " << totalBytes << " bytes " << std::fixed << std::setprecision(2)
			<< (double) totalBytes / pow(2, 30) << " GB" << std::endl;
	if (allocErrors > 0)
		out << "Problem !!! " << allocErrors << " chunk(s) could not be allocated" << std::endl;
	return buffers.size();
}

// -------------------------------------------------------------------------------
std::vector<PlatformEntry> OclEngine::enumeratePlatforms() {
	std::vector<PlatformEntry> entries;
	std::vector<cl::Platform> platforms;
	cl_int err = cl::Platform::get(&platforms);
	if (err != CL_SUCCESS)
		return entries;
	for (auto &p : platforms) {
		PlatformEntry pe;
		pe.name = p.getInfo<CL_PLATFORM_NAME>();
		pe.vendor = p.getInfo<CL_PLATFORM_VENDOR>();
		pe.version = p.getInfo<CL_PLATFORM_VERSION>();
		std::vector<cl::Device> devices;
		p.getDevices(CL_DEVICE_TYPE_ALL, &devices);
		for (auto &d : devices) {
			DeviceEntry de;
			de.name = d.getInfo<CL_DEVICE_NAME>();
			de.vendor = d.getInfo<CL_DEVICE_VENDOR>();
			de.globalMem = d.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>();
			de.maxAllocMem = d.getInfo<CL_DEVICE_MAX_MEM_ALLOC_SIZE>();
			de.type = d.getInfo<CL_DEVICE_TYPE>();
			de.available = d.getInfo<CL_DEVICE_AVAILABLE>();
			pe.devices.push_back(de);
		}
		entries.push_back(pe);
	}
	return entries;
}
// -------------------------------------------------------------------------------
std::string OclEngine::deviceName() const {
	return device.getInfo<CL_DEVICE_NAME>();
}
// -------------------------------------------------------------------------------
cl_ulong OclEngine::globalMemory() const {
	return device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>();
}
// -------------------------------------------------------------------------------
size_t OclEngine::plannedChunkCount(int chunkSize) const {
	if (chunkSize <= 0)
		return 0;
	// 64 bit: the old 32 bit "unsigned long" wrapped to zero at 4096 MB
	// chunks and the map came back empty
	const uint64_t mSIZE = (uint64_t) chunkSize * (1ull << 20);
	if (mSIZE <= 1)
		return 0;
	// same formula as AllocBuffers(): the total minus the reserved
	// headroom, capped by the DXGI dedicated-VRAM budget, whole chunks
	// plus the uneven final chunk
	const cl_ulong globalMem = device.getInfo<CL_DEVICE_GLOBAL_MEM_SIZE>();
	const cl_ulong headroom = vramHeadroomBytes(globalMem);
	if (globalMem <= headroom)
		return 0;
	cl_ulong budget = globalMem - headroom;
	const unsigned long long dxgiBudget = dxgiDedicatedBudget(globalMem);
	if (dxgiBudget > 0 && dxgiBudget < budget)
		budget = (cl_ulong) dxgiBudget;
	/** the shared plan formula (VramPolicy.hpp): whole chunks plus the
	 * uneven final chunk; a budget below one chunk plans nothing, the
	 * same refusal AllocBuffers() makes */
	unsigned long long partialPlan = 0;
	return vramPlanChunks(budget, mSIZE, &partialPlan);
}
// -------------------------------------------------------------------------------
OclEngine::~OclEngine() {
}
// -------------------------------------------------------------------------------
cl::Program OclEngine::CreateProgram() {
	std::string src =
			R"(
__kernel void membench_write(__global int4 *dst){
	int no = get_global_id(0);
	dst[no] = (int4)125;
} )";

	cl::Program::Sources sources(1, src);
	cl_int err = CL_SUCCESS;
	cl::Program prg(context, sources, &err);
	if (err != CL_SUCCESS) {
		throw std::runtime_error(std::string("program creation failed: ") + clErrorName(err));
	}

	err = prg.build("-cl-std=CL1.2");
	if (err) {
		out << "error:" << clErrorName(err) << " info:"
				<< prg.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device) << std::endl;
		throw std::runtime_error(std::string("program build failed: ") + clErrorName(err));
	}
	return prg;
}
