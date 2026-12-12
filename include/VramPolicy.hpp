#ifndef VRAMPOLICY_H_
#define VRAMPOLICY_H_

#ifdef _WIN32
#include <windows.h>
#else
#include <cstdio>
#include <cstring>
#endif

/**
 * The VRAM headroom every backend reserves for the desktop, the display
 * driver and other processes before it starts allocating benchmark chunks.
 *
 * The rule is total/8 of the device memory (minimum 256 MB). The earlier
 * total/16 (minimum 128 MB) still filled a Windows card with a display
 * attached almost to the brim: the WDDM driver then evicted and paged the
 * benchmark buffers around and the last chunks crawled. Backends that can
 * query the free VRAM (CUDA, ROCm) budget over the free part only - the
 * headroom stays the safety margin on top of that. Backends without a free
 * memory query (OpenCL, Vulkan) budget over the total and rely on this
 * headroom to leave the desktop's share untouched.
 */
inline unsigned long long vramHeadroomBytes(unsigned long long totalMem) {
	unsigned long long headroom = totalMem / 8;
	if (headroom < (256ull << 20))
		headroom = 256ull << 20;
	return headroom;
}

/**
 * Available physical host RAM in bytes (0 when the platform cannot report
 * it). Every worker holds one chunk-sized readback buffer and the run
 * keeps a chunk-sized reference on the host, so with huge chunks many
 * workers can commit more RAM than the machine has and the system starts
 * paging - the GUI caps the worker count with this figure.
 */
inline unsigned long long hostAvailBytes() {
#ifdef _WIN32
	MEMORYSTATUSEX st;
	st.dwLength = sizeof(st);
	if (GlobalMemoryStatusEx(&st))
		return (unsigned long long) st.ullAvailPhys;
	return 0;
#else
	FILE *f = fopen("/proc/meminfo", "r");
	if (f == NULL)
		return 0;
	char line[128];
	unsigned long long kb = 0;
	while (fgets(line, sizeof(line), f) != NULL) {
		if (strncmp(line, "MemAvailable:", 13) == 0) {
			if (sscanf(line + 13, " %llu", &kb) != 1)
				kb = 0;
			break;
		}
	}
	fclose(f);
	return kb * 1024ull;
#endif
}

#endif /* VRAMPOLICY_H_ */