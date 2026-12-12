// ---------------------------------------------------------------------------
// poclmembench WinGUI - failing chunk clustering (VRAM diagnostics)
//
// When chunks fail their memory ranges are merged into clusters: chunks
// failing one after another in the address space point at one region of
// the VRAM, while errors spread over the whole space look like a failing
// stick/channel (the memory controller interleaves across the channels)
// or like a systemic problem (heat, driver). The backends collect the
// ranges of the failing chunks and print the clusters here. OpenCL has
// no device address API, so it clusters by its MB offsets instead.
// ---------------------------------------------------------------------------
#ifndef FAILCLUSTER_HPP
#define FAILCLUSTER_HPP

#include <algorithm>
#include <ostream>
#include <utility>
#include <vector>

namespace failcluster {

/** one failing memory range, [start, end) in the caller's unit */
typedef std::pair<unsigned long long, unsigned long long> Range;

/** sort + merge overlapping or touching ranges (works on a copy) */
inline std::vector<Range> merge(std::vector<Range> ranges) {
	std::sort(ranges.begin(), ranges.end());
	std::vector<Range> out;
	for (size_t i = 0; i < ranges.size(); i++) {
		if (!out.empty() && ranges[i].first <= out.back().second)
			out.back().second = std::max(out.back().second, ranges[i].second);
		else
			out.push_back(ranges[i]);
	}
	return out;
}

/**
 * Print the merged clusters plus the interpretation hint. hex prints the
 * range values as addresses, unit is appended to every range line
 * ("MB" for the OpenCL fallback, "" for byte addresses in hex).
 */
inline void report(std::ostream &out, const std::vector<Range> &clusters,
		const char *unit, bool hex) {
	out << "fail clusters: " << clusters.size()
			<< " region(s) of the failed chunks:" << std::endl;
	for (size_t i = 0; i < clusters.size(); i++) {
		out << "  region " << (i + 1) << ": ";
		if (hex) {
			out << "0x" << std::hex << clusters[i].first << " - 0x"
					<< clusters[i].second << std::dec;
		} else {
			out << clusters[i].first << " - " << clusters[i].second;
		}
		if (unit && unit[0] != '\0')
			out << " " << unit;
		out << std::endl;
	}
	out << "errors in one region point at that part of the VRAM; errors"
			" spread over all regions point at a failing stick/channel"
			" (memory is interleaved across the channels) or at heat or"
			" the driver." << std::endl;
}

}

#endif // FAILCLUSTER_HPP