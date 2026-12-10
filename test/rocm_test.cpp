// ---------------------------------------------------------------------------
// poclmembench - ROCm backend test.
//
// Lists the ROCm (AMD/HIP) devices and runs a small fill benchmark (16 MB
// chunks, few repeats, capped chunk count) on the first one, verifying CRC and
// artifact check end to end. Skips with a passing result when no ROCm device
// is present, so the test is safe on machines without an AMD GPU/driver.
//
// Only built when the project is configured with -DPOCLENGBENCH_ENABLE_ROCM=ON
// (the backend needs the HIP SDK and hipcc).
// ---------------------------------------------------------------------------
#include <iostream>
#include <vector>

#include "RocmBackend.hpp"

int main() {
	if (!rocmBackend::compiledIn()) {
		std::cout << "SKIP: ROCm backend was not compiled in" << std::endl;
		return 0;
	}
	if (!rocmBackend::available()) {
		std::cout << "SKIP: no ROCm device available" << std::endl;
		return 0;
	}
	std::vector<BackendDeviceInfo> devices = rocmBackend::enumerate();
	if (devices.empty()) {
		std::cout << "SKIP: ROCm enumerate() returned no devices"
				<< std::endl;
		return 0;
	}
	for (size_t i = 0; i < devices.size(); i++) {
		std::cout << "device " << i << ": " << devices[i].name << " ("
				<< devices[i].vendor << ", "
				<< devices[i].globalMem / (1024ull * 1024ull) << " MB, "
				<< (devices[i].isGpu ? "gpu" : "other") << ")" << std::endl;
	}

	// small capped run: keep it quick even on GPUs with a lot of VRAM
	int result = rocmBackend::run(0, 16, 3, std::cout, ChunkObserver(),
			4);
	if (result != 0) {
		std::cout << "FAIL: benchmark reported failures" << std::endl;
		return 1;
	}
	std::cout << "PASS" << std::endl;
	return 0;
}