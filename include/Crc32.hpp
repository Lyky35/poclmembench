#ifndef CRC32_HPP_
#define CRC32_HPP_

#include <cstddef>
#include <cstdint>
#include <cstring>

/**
 * Table driven CRC-32 (IEEE 802.3 / ITU-T V.42, polynomial 0xEDB88320),
 * slice-by-8: eight bytes per table step, identical results to the
 * byte-at-a-time version but several times faster - the benchmark hashes
 * a whole chunk (up to 512 MB) after every readback.
 * Used to verify the content of every benchmark chunk read back from the
 * device.
 */
namespace crc32 {

namespace detail {

inline void buildTable(uint32_t *v) {
	for (uint32_t i = 0; i < 256; i++) {
		uint32_t c = i;
		for (int bit = 0; bit < 8; bit++)
			c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
		v[i] = c;
	}
}

/**
 * Slice tables: t[0] is the plain reflected table, t[k][x] is the state
 * update a byte x produces when it enters k bytes before the end of an
 * eight byte group: t[k][x] = (t[k-1][x] >> 8) ^ t[0][t[k-1][x] & 0xFF].
 */
struct SliceTables {
	uint32_t t[8][256];
	SliceTables() {
		buildTable(t[0]);
		for (int k = 1; k < 8; k++)
			for (int i = 0; i < 256; i++) {
				uint32_t c = t[k - 1][i];
				t[k][i] = (c >> 8) ^ t[0][c & 0xFFu];
			}
	}
};

inline const SliceTables& slices() {
	static const SliceTables s;
	return s;
}

/** little endian load that is safe for unaligned pointers */
inline uint32_t load32(const unsigned char *p) {
	uint32_t v;
	std::memcpy(&v, p, 4);
	return v;
}

}

inline uint32_t init() {
	return 0xFFFFFFFFu;
}

inline uint32_t update(uint32_t crc, const void *data, size_t len) {
	const unsigned char *p = static_cast<const unsigned char*>(data);
	const uint32_t (*t)[256] = detail::slices().t;
	for (; len >= 8; len -= 8, p += 8) {
		uint32_t d0 = detail::load32(p) ^ crc;
		uint32_t d1 = detail::load32(p + 4);
		crc = t[7][d0 & 0xFFu] ^ t[6][(d0 >> 8) & 0xFFu]
				^ t[5][(d0 >> 16) & 0xFFu] ^ t[4][d0 >> 24] ^ t[3][d1 & 0xFFu]
				^ t[2][(d1 >> 8) & 0xFFu] ^ t[1][(d1 >> 16) & 0xFFu]
				^ t[0][d1 >> 24];
	}
	/** tail: byte at a time with the plain table (t[0] of the slices) */
	for (; len > 0; len--, p++)
		crc = t[0][(crc ^ *p) & 0xFFu] ^ (crc >> 8);
	return crc;
}

inline uint32_t finish(uint32_t crc) {
	return crc ^ 0xFFFFFFFFu;
}

inline uint32_t compute(const void *data, size_t len) {
	return finish(update(init(), data, len));
}

}

#endif /* CRC32_HPP_ */