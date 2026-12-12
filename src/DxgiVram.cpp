// ---------------------------------------------------------------------------
// poclmembench - free dedicated VRAM on Windows via DXGI (dxgi1_4).
//
// OpenCL has no free-memory query, so the engine budgets over the total
// minus a fixed headroom - a guess that overfilled cards whose desktop
// already holds more than the guess (the WDDM driver then evicted and
// paged the chunks and the last chunks crawled). Windows exposes the real
// figure: DXGI reports an adapter's video memory in a LOCAL segment (the
// dedicated VRAM) and a NON_LOCAL segment (shared system memory), and
// grants each process a budget inside the LOCAL segment - staying under
// it is what keeps the driver from paging. This file matches the adapter
// to the device by its dedicated memory size and reports that budget; on
// any failure or a non-sane figure it returns 0 and the caller keeps its
// headroom-based budget.
//
// DXGI is a Windows system DLL (present since Vista); only the budget
// query needs Windows 8.1 / DXGI 1.4, and an older or missing piece just
// falls back. Linked through libdxgi.a; the GUIDs are defined locally so
// no extra import library is needed.
// ---------------------------------------------------------------------------
#include "DxgiVram.hpp"

#ifdef _WIN32

#define INITGUID
#include <windows.h>
#include <dxgi.h>
#include <dxgi1_4.h>

#include <mutex>

namespace {

/** serialises the factory/adapter cache across the planning thread and
 * the worker threads that re-query the telemetry */
std::mutex g_dxgiMutex;
IDXGIFactory1 *g_factory = NULL;
IDXGIAdapter3 *g_adapter = NULL; /** matched adapter, held open */
unsigned long long g_dedicated = 0; /** its dedicated VRAM size */
unsigned long long g_matchedTotal = 0; /** the device size it was matched to */

void releaseLocked() {
	if (g_adapter) {
		g_adapter->Release();
		g_adapter = NULL;
	}
	if (g_factory) {
		g_factory->Release();
		g_factory = NULL;
	}
	g_dedicated = 0;
	g_matchedTotal = 0;
}

/** the adapter whose DedicatedVideoMemory is closest to approxTotalMem,
 * within 25%: driver carve-outs stay inside the tolerance while a
 * shared-memory iGPU (dedicated ~ 0) stays out. Returns false when no
 * adapter matches, leaving nothing cached. */
bool matchLocked(unsigned long long approxTotalMem) {
	if (!g_factory) {
		IDXGIFactory1 *factory = NULL;
		if (FAILED(CreateDXGIFactory1(IID_IDXGIFactory1, (void **) &factory))
				|| !factory)
			return false;
		g_factory = factory;
	}
	IDXGIAdapter3 *best = NULL;
	unsigned long long bestDedicated = 0;
	unsigned long long bestDist = (unsigned long long) -1;
	IDXGIAdapter1 *adapter = NULL;
	for (UINT i = 0; SUCCEEDED(g_factory->EnumAdapters1(i, &adapter)); i++) {
		DXGI_ADAPTER_DESC1 desc;
		memset(&desc, 0, sizeof(desc));
		adapter->GetDesc1(&desc);
		const unsigned long long dedicated =
				(unsigned long long) desc.DedicatedVideoMemory;
		const unsigned long long dist = dedicated > approxTotalMem
				? dedicated - approxTotalMem : approxTotalMem - dedicated;
		/** relative distance in per-mille so the 25% threshold stays in
		 * integers; a zero-size device would divide by zero, guarded */
		const unsigned long long rel = approxTotalMem > 0
				? dist * 1000 / approxTotalMem : 0;
		if (rel <= 250) {
			/** only an adapter that answers the budget query is a
			 * candidate; keep its IDXGIAdapter3 interface (the object
			 * supports both, but the pointers differ) */
			IDXGIAdapter3 *a3 = NULL;
			bool candidate = SUCCEEDED(adapter->QueryInterface(
					IID_IDXGIAdapter3, (void **) &a3)) && a3 != NULL;
			if (candidate) {
				DXGI_QUERY_VIDEO_MEMORY_INFO info;
				memset(&info, 0, sizeof(info));
				candidate = SUCCEEDED(a3->QueryVideoMemoryInfo(0,
						DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info));
			}
			if (candidate && dist < bestDist) {
				if (best)
					best->Release();
				best = a3;     /** ownership moves to the cache */
				a3 = NULL;
				bestDedicated = dedicated;
				bestDist = dist;
			}
			if (a3)
				a3->Release();
		}
		adapter->Release();
	}
	if (!best)
		return false;
	g_adapter = best;
	g_dedicated = bestDedicated;
	g_matchedTotal = approxTotalMem;
	return true;
}

/** the budget sanity gate: the OS budget must sit inside the adapter's
 * dedicated segment. A figure above it budgets shared memory (UMA) or a
 * software rasterizer with no real limit, which is not the dedicated-VRAM
 * headroom the run wants, so it reads as 0 and the caller falls back. */
bool saneBudget(unsigned long long budget) {
	return budget > 0 && budget <= g_dedicated;
}

} // namespace

unsigned long long dxgiDedicatedBudget(unsigned long long approxTotalMem,
		unsigned long long *usageBytes) {
	if (usageBytes)
		*usageBytes = 0;
	if (approxTotalMem == 0)
		return 0;
	std::lock_guard<std::mutex> lk(g_dxgiMutex);
	/** re-match when the device size changed (a different GPU selected) */
	if (g_adapter && g_matchedTotal != approxTotalMem)
		releaseLocked();
	if (!g_adapter && !matchLocked(approxTotalMem))
		return 0;
	DXGI_QUERY_VIDEO_MEMORY_INFO info;
	memset(&info, 0, sizeof(info));
	if (FAILED(g_adapter->QueryVideoMemoryInfo(0,
			DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
		return 0;
	if (usageBytes)
		*usageBytes = (unsigned long long) info.CurrentUsage;
	const unsigned long long budget = (unsigned long long) info.Budget;
	return saneBudget(budget) ? budget : 0;
}

unsigned long long dxgiDedicatedBudgetNow(unsigned long long *usageBytes) {
	if (usageBytes)
		*usageBytes = 0;
	std::lock_guard<std::mutex> lk(g_dxgiMutex);
	if (!g_adapter)
		return 0;
	DXGI_QUERY_VIDEO_MEMORY_INFO info;
	memset(&info, 0, sizeof(info));
	if (FAILED(g_adapter->QueryVideoMemoryInfo(0,
			DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
		return 0;
	if (usageBytes)
		*usageBytes = (unsigned long long) info.CurrentUsage;
	const unsigned long long budget = (unsigned long long) info.Budget;
	return saneBudget(budget) ? budget : 0;
}

void dxgiVramClose() {
	std::lock_guard<std::mutex> lk(g_dxgiMutex);
	releaseLocked();
}

#endif /* _WIN32 */