#ifndef DXGIVRAM_H_
#define DXGIVRAM_H_

/**
 * Free dedicated VRAM on Windows, for the backend without a memory
 * query (OpenCL).
 *
 * OpenCL has no free-memory API, so a run budgets over the total minus
 * a fixed headroom - a guess, and on a card whose desktop holds more
 * than the guess the WDDM driver evicted and paged the chunks around
 * and the last chunks crawled (VRAM at 99% before the tail). Windows
 * knows the real figure: DXGI reports an adapter's video memory in two
 * segments - LOCAL (the dedicated VRAM) and NON_LOCAL (shared system
 * memory) - and grants every process a budget inside the dedicated
 * segment: staying under it is exactly what keeps the driver from
 * paging allocations. The budget therefore is the free dedicated VRAM
 * this process may fill.
 *
 * The adapter is matched to the device by its dedicated memory size
 * (CL_DEVICE_GLOBAL_MEM_SIZE vs. DXGI_ADAPTER_DESC1.DedicatedVideoMemory,
 * 25% tolerance, closest wins). When no adapter matches, DXGI is
 * unavailable, or the figure is not sane (zero, or above the adapter's
 * dedicated size - a software rasterizer has no real limit), every
 * figure is 0 and the callers keep their headroom-based budget.
 */
#ifdef _WIN32

/**
 * Opens (or reuses) the DXGI adapter whose dedicated VRAM best matches
 * approxTotalMem and returns the dedicated-VRAM budget (bytes) the OS
 * grants this process for the LOCAL segment. *usageBytes, when not NULL,
 * receives what this process currently holds in that segment. 0 means
 * "no usable DXGI figure".
 */
unsigned long long dxgiDedicatedBudget(unsigned long long approxTotalMem,
		unsigned long long *usageBytes = 0);

/**
 * Re-queries the adapter dxgiDedicatedBudget() already opened (no
 * re-match): the same figures for the per-chunk telemetry while the
 * workers run. 0 when nothing is open or the query fails.
 */
unsigned long long dxgiDedicatedBudgetNow(
		unsigned long long *usageBytes = 0);

/** Releases the cached DXGI factory and adapter. The cache re-matches
 * on its own when the device size changes, so closing is optional. */
void dxgiVramClose();

#else

inline unsigned long long dxgiDedicatedBudget(unsigned long long,
		unsigned long long * = 0) {
	return 0;
}
inline unsigned long long dxgiDedicatedBudgetNow(
		unsigned long long * = 0) {
	return 0;
}
inline void dxgiVramClose() {
}

#endif

#endif /* DXGIVRAM_H_ */