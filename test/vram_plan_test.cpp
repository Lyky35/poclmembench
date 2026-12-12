// ---------------------------------------------------------------------------
// poclmembench - VRAM chunk plan test (VramPolicy.hpp).
//
// The chunk plan formula is shared by every backend (OpenCL, CUDA, ROCm,
// Vulkan) and the GUI chunk map; this test pins its behaviour on the
// interesting remainders so the map and the allocation can never drift
// apart on any chunk size.
// ---------------------------------------------------------------------------
#include <cassert>
#include <iostream>

#include "VramPolicy.hpp"

int main() {
	const unsigned long long MB = 1ull << 20;
	unsigned long long partial = 12345; /** must be reset by the call */

	// empty budget / zero chunk: no plan
	assert(vramPlanChunks(0, 128 * MB, &partial) == 0);
	assert(partial == 0);
	assert(vramPlanChunks(1024 * MB, 0, &partial) == 0);
	assert(partial == 0);
	assert(vramPlanChunks(1024 * MB, 0, NULL) == 0);

	// exact fit: whole chunks only
	assert(vramPlanChunks(512 * MB, 128 * MB, &partial) == 4);
	assert(partial == 0);

	// one chunk exactly
	assert(vramPlanChunks(128 * MB, 128 * MB, &partial) == 1);
	assert(partial == 0);

	// remainder below 1 MB: skipped, whole chunks only
	assert(vramPlanChunks(512 * MB + 512 * 1024, 128 * MB, &partial) == 4);
	assert(partial == 0);
	// int4 alignment: a 15 byte remainder aligns down to 0
	assert(vramPlanChunks(512 * MB + 15, 128 * MB, &partial) == 4);
	assert(partial == 0);
	// 1 MB + 15 bytes align down to exactly 1 MB: still a partial
	assert(vramPlanChunks(512 * MB + (1ull << 20) + 15, 128 * MB, &partial)
			== 5);
	assert(partial == (1ull << 20));

	// remainder of exactly 1 MB: uneven final chunk
	assert(vramPlanChunks(512 * MB + MB, 128 * MB, &partial) == 5);
	assert(partial == MB);

	// large remainder: the whole rest becomes the final chunk
	assert(vramPlanChunks(512 * MB + 100 * MB, 128 * MB, &partial) == 5);
	assert(partial == 100 * MB);

	// budget smaller than one chunk: the chunk does not fit, no plan
	// (the OpenCL engine refuses it the same way, so the map and the run
	// agree on an empty plan)
	assert(vramPlanChunks(64 * MB, 128 * MB, &partial) == 0);
	assert(partial == 0);
	assert(vramPlanChunks(MB, 128 * MB, &partial) == 0);
	assert(partial == 0);

	// the Win64 overflow case: 24 GB card, 3 GB headroom, 4096 MB chunks
	// (unsigned long is 32 bit on Windows, so the old math wrapped)
	const unsigned long long budget = 24ull * 1024 * MB - 3072 * MB;
	assert(vramPlanChunks(budget, 4096ull * MB, &partial) == 6);
	assert(partial == 1024 * MB);

	// 4096 MB chunks over an exact multiple: no phantom partial
	assert(vramPlanChunks(5 * 4096ull * MB, 4096ull * MB, &partial) == 5);
	assert(partial == 0);

	std::cout << "PASS" << std::endl;
	return 0;
}