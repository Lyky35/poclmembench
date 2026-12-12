#ifndef VRAMPOLICY_H_
#define VRAMPOLICY_H_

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

#endif /* VRAMPOLICY_H_ */