// ---------------------------------------------------------------------------
// poclmembench - Vulkan backend test.
//
// Lists the Vulkan devices and runs a small fill benchmark (16 MB chunks,
// few repeats, capped chunk count) on the first one, verifying CRC and
// artifact check end to end. Skips with a passing result when no Vulkan
// device is present, so the test is safe on machines without GPU/driver.
// ---------------------------------------------------------------------------
#include <iostream>
#include <vector>

#include "VulkanBackend.hpp"

int main() {
	if (!vulkanBackend::available()) {
		std::cout << "SKIP: no Vulkan loader/device available" << std::endl;
		return 0;
	}
	std::vector<BackendDeviceInfo> devices = vulkanBackend::enumerate();
	if (devices.empty()) {
		std::cout << "SKIP: Vulkan enumerate() returned no devices"
				<< std::endl;
		return 0;
	}
	for (size_t i = 0; i < devices.size(); i++) {
		std::cout << "device " << i << ": " << devices[i].name << " ("
				<< devices[i].vendor << ", "
				<< devices[i].globalMem / (1024ull * 1024ull) << " MB, "
				<< (devices[i].isGpu ? "gpu" : "other") << ")" << std::endl;
	}

	// small capped run: keep it quick, also on software devices (lavapipe)
	// which report the whole system RAM as device local memory
	int result = vulkanBackend::run(0, 16, 3, std::cout, ChunkObserver(),
			4);
	if (result != 0) {
		std::cout << "FAIL: benchmark reported failures" << std::endl;
		return 1;
	}
	std::cout << "PASS" << std::endl;
	return 0;
}