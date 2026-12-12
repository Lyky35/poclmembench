// ---------------------------------------------------------------------------
// poclmembench 2.9 - native Windows GUI frontend
//
// Win32 application without external UI dependencies. It reuses the OclEngine
// benchmark core: the engine output is captured through a std::streambuf and
// forwarded to the log window, the chunk observer callback will drive the
// VRAM chunk grid.
// ---------------------------------------------------------------------------
#include <windows.h>
#include <windowsx.h>
#include <commctrl.h>
#include <richedit.h>
#include <atomic>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <mutex>
#include <ctype.h>
#include <cstring>
#include <exception>
#include <memory>
#include <ostream>
#include <string>
#include <thread>
#include <vector>

#include "OclEngine.hpp"
#include "BenchBackend.hpp"
#include "Version.h"
#include "DxgiVram.hpp"
#include "VramPolicy.hpp"
#include "CudaBackend.hpp"
#include "RocmBackend.hpp"
#include "VulkanBackend.hpp"

// ---------------------------------------------------------------- constants
static const char *APP_TITLE = "poclmembench 2.9";
/** thin window: the dropdowns carry short names and the platform entry
 * only the running driver version, so nothing needs a wide client */
static const int WINDOW_W = 560;
static const int WINDOW_H = 620;

// control ids
#define ID_PLATFORM_COMBO 101
#define ID_DEVICE_COMBO   102
#define ID_RADIO_OPENCL   103
#define ID_RADIO_CUDA     104
#define ID_RADIO_ROCM     105
#define ID_CHUNK_COMBO    106
#define ID_RUN_BUTTON     107
#define ID_LOG_BUTTON     108
#define ID_LOG_EDIT       109
#define ID_STATUS         110
#define ID_RADIO_VULKAN   111
#define ID_SIMUL_CHECK    112 /** "Simultaneous chunks" checkbox */
#define ID_SIMUL_WARN     113 /** red warning, shown when X > 4 cores */
#define ID_CUDA_COMBO     114 /** PTX era selector, shown for CUDA */
#define ID_STRESS_BUTTON  116
#define ID_LOGFILE_CHECK  117 /** "Log to file", unchecked by default */
#define ID_SIMUL_CORES    118 /** core count dropdown, enabled by the checkbox */

// custom window messages
#define WM_APP_PLATFORMS (WM_APP + 1) /** enumeratePlatforms() finished */
#define WM_APP_LOG       (WM_APP + 2) /** one log line, LPARAM = new std::string* */
#define WM_APP_DONE      (WM_APP + 3) /** benchmark finished, wParam = result */
#define WM_APP_CHUNKSTART (WM_APP + 4) /** chunk started, wParam = chunk index, LPARAM = new ChunkResult* */
#define WM_APP_CHUNKDONE  (WM_APP + 5) /** chunk verified, wParam = index, LPARAM = new ChunkResult* */
#define WM_APP_BACKENDS   (WM_APP + 6) /** backend probe done, wParam bit0 = CUDA, bit1 = ROCm, bit2 = Vulkan available */
#define WM_APP_BACKENDNOTE (WM_APP + 7) /** backend probe note, LPARAM = new std::string* */

// VRAM chunk grid geometry (client coordinates). The grid spans from below
// the control rows to the log toggle button (above the log window when it
// is visible, above the "log to file" row when it is hidden) and stretches
// with the client width, so the block map scales with the window size.
// Its top edge is dynamic (g_gridTop): right below the chunk row while the
// red warning is hidden, a row lower while the warning is shown, so no
// dead space is left between the controls and the segments.
#define GRID_X    12
#define LEGEND_H  22
#define GRID_MARGIN 6 /** gap between grid, log button and log window */
/** height of the hint strip while no chunk map is loaded: the freed
 * height goes to the log window instead of leaving dead space open */
#define GRID_PLACEHOLDER_H 48
/** log toggle button row between the grid and the log window */
#define LOG_BTN_H 22

// console log window: top edge fixed below the grid, anchored to the bottom
// edge above the status bar so it stretches with the client area
#define LOG_MIN_H   60
/** smallest client area the layout supports (grid + log + status bar) */
#define CLIENT_MIN_W 544
#define CLIENT_MIN_H 530

// chunk block colors, defrag style
#define COLOR_CHUNK_IDLE    RGB(130, 130, 130) /** disabled gray before the test */
#define COLOR_CHUNK_RUNNING RGB(120, 190, 255) /** light blue while benchmarking */
#define COLOR_CHUNK_OK      RGB( 60, 175,  75) /** green when verified OK */
#define COLOR_CHUNK_FAILED  RGB(215,  60,  50) /** red on crc/error/artifact failure */

/** chunk size choices when the device memory is unknown, in MB; with a
 * known device the list runs 16 MB upwards in *2 steps up to half the VRAM */
static const int CHUNK_SIZES_FALLBACK[] = { 16, 32, 64, 128, 256, 512 };
static const int CHUNK_SIZE_DEFAULT = 128;
static const int BENCH_REPEATS = 100;

/** PTX era choices of the CUDA version selector, mapped onto the PTX
 * ladder rungs of CudaBackend (0 = try everything, newest first) */
static const int CUDA_PTX_AUTO = 0;
static const int CUDA_PTX_101 = 1; /** CUDA 10.1+, PTX ISA 6.4, rungs 1-2 */
static const int CUDA_PTX_60 = 2; /** CUDA 6.0-10.0, PTX ISA 4.0, rung 3 */
static const int CUDA_PTX_50 = 3; /** CUDA 5.0-5.5, PTX ISA 3.1, rung 4 */

// ------------------------------------------------------------------- state
static HWND g_main = NULL;
static HWND g_platformCombo = NULL;
static HWND g_deviceCombo = NULL;
static HWND g_radioOpencl = NULL;
static HWND g_radioCuda = NULL;
static HWND g_radioRocm = NULL;
static HWND g_radioVulkan = NULL;
static HWND g_chunkCombo = NULL;
static HWND g_runButton = NULL;
static HWND g_stressButton = NULL;
static HWND g_logButton = NULL;
static HWND g_simulCheck = NULL;
static HWND g_simulCores = NULL;
static HWND g_simulWarning = NULL;
static HWND g_cudaCombo = NULL;
static HWND g_cudaLabel = NULL;
static HWND g_logFileCheck = NULL;
static HFONT g_warnFont = NULL;
static HWND g_logEdit = NULL;
static HWND g_status = NULL;
static HFONT g_logFont = NULL;
/** the log window is a RichEdit when a rich edit class loaded (allows the
 * bold green/red completion lines); a plain EDIT is the fallback */
static bool g_richEdit = false;
/** rich edit window class found at startup, NULL for the EDIT fallback */
static const char *g_richClass = NULL;

static std::vector<PlatformEntry> g_platforms; /** cached enumeration result */
/** device list of each non-OpenCL backend, filled by the probe; the
 * platform dropdown shows the list of the selected backend */
static std::vector<BackendDeviceInfo> g_backendDevs[4];
/** backend versions for the platform dropdown: CUDA driver version
 * (0 = unknown) and the ROCm runtime version string */
static int g_cudaDriverVersion = 0;
static std::string g_rocmVersion;
static bool g_running = false;
/** set by the Stop button; the bench thread sees it through the chunk
 * observer, which then returns false to stop the backend */
static std::atomic<bool> g_stopRequested(false);
/** the log window starts visible and sticks to the bottom while it fills */
static bool g_logVisible = true;
/** dynamic top edge of the chunk grid: below the chunk row, or one row
 * lower while the red warning is shown (set by layoutBottom) */
static int g_gridTop = 146;

/** display state of one VRAM chunk block */
enum ChunkState { CS_IDLE = 0, CS_RUNNING = 1, CS_OK = 2, CS_FAILED = 3 };

/** WM_APP_BACKENDS probe result: bit0 CUDA, bit1 ROCm, bit2 Vulkan present */
static unsigned g_backendFlags = 0;

static std::vector<ChunkState> g_chunkStates;
static std::vector<ChunkResult> g_chunkResults;
/** MB of the uneven final chunk when the plan's budget remainder became a
 * smaller last block, 0 when every block is the same size: the map draws
 * the last block at its share of the cell width */
static unsigned g_partialMB = 0;

/** block layout of the chunk grid, computed from the chunk count */
struct GridLayout {
	int cell; /** block edge length in pixels */
	int gap;  /** space between blocks in pixels */
	int cols; /** blocks per row */
	int rows; /** number of rows */
};
static GridLayout g_layout = { 0, 0, 0, 0 };
/** client-area rectangle of the chunk grid, recomputed on every resize and
 * whenever the log window is shown or hidden, so the block map scales with
 * the window */
static RECT g_gridRect = { 0, 0, 0, 0 };

static HFONT g_uiFont = NULL;
static HBRUSH g_chunkBrushes[4] = { NULL, NULL, NULL, NULL };
static HPEN g_chunkPen = NULL;
static HWND g_popup = NULL;   /** chunk detail popup, created on first click */
static std::string g_popupText; /** text displayed inside the popup */

// ------------------------------------------------------------------ helpers

/** remove ANSI escape sequences (color codes) from a string */
static void stripAnsi(std::string &s) {
	std::string r;
	r.reserve(s.size());
	for (size_t i = 0; i < s.size(); i++) {
		if (s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[') {
			size_t j = i + 2;
			while (j < s.size() && (isdigit((unsigned char) s[j]) || s[j] == ';'))
				j++;
			if (j < s.size() && s[j] == 'm') {
				i = j; // skip the whole escape sequence
				continue;
			}
		}
		r.push_back(s[i]);
	}
	s.swap(r);
}

/** append one line to the log window (takes ownership of nothing) */
/** mirror of the console log, written to a file in the folder the
 * program was started from; shared by the UI thread and the bench
 * thread, hence the mutex */
static std::ofstream g_logFile;
static std::mutex g_logFileMutex;

static void logFileLine(const std::string &line) {
	std::lock_guard<std::mutex> lk(g_logFileMutex);
	if (g_logFile.is_open())
		g_logFile << line << "\n";
}

/** park the caret on the end of the text and scroll it into view.
 * EM_SCROLLCARET alone is a no-op on some RichEdit versions, so the
 * vertical scroll bar is forced to the bottom as well: the two together
 * stick the log to the latest line on every edit/richedit version */
static void scrollLogToEnd() {
	if (!g_logEdit)
		return;
	SendMessageA(g_logEdit, EM_SETSEL, (WPARAM) -1, (LPARAM) -1);
	SendMessageA(g_logEdit, EM_SCROLLCARET, 0, 0);
	SendMessageA(g_logEdit, WM_VSCROLL, SB_BOTTOM, 0);
}

/** puts one line into the log window only; the file mirror happens in
 * appendLog()/LogStreamBuf, never twice for the same line. The log window
 * is a RichEdit when available: the character format is reset to the
 * default before every plain line, so styled completion lines never leak
 * their format into the following text */
static void appendLogGui(const std::string &line) {
	if (!g_logEdit)
		return;
	if (g_richEdit) {
		CHARFORMAT2A cf;
		memset(&cf, 0, sizeof(cf));
		cf.cbSize = sizeof(cf);
		SendMessageA(g_logEdit, EM_SETCHARFORMAT, SCF_SELECTION,
				(LPARAM) &cf);
	}
	// the edit control needs CRLF to start a new line for every chunk
	std::string text = line;
	text += "\r\n";
	int len = GetWindowTextLengthA(g_logEdit);
	SendMessageA(g_logEdit, EM_SETSEL, (WPARAM) len, (LPARAM) len);
	SendMessageA(g_logEdit, EM_REPLACESEL, FALSE, (LPARAM) text.c_str());
	/** always scroll down to the latest line (see scrollLogToEnd) */
	scrollLogToEnd();
}

/** appends one line styled bold + colored (RichEdit only; a plain EDIT
 * fallback just gets the unstyled line) */
static void appendLogStyled(const std::string &line, bool bold,
		COLORREF color) {
	if (!g_richEdit) {
		appendLogGui(line);
		return;
	}
	CHARFORMAT2A cf;
	memset(&cf, 0, sizeof(cf));
	cf.cbSize = sizeof(cf);
	cf.dwMask = CFM_BOLD | CFM_COLOR;
	if (bold)
		cf.dwEffects |= CFE_BOLD;
	cf.crTextColor = color;
	SendMessageA(g_logEdit, EM_SETCHARFORMAT, SCF_SELECTION, (LPARAM) &cf);
	int len = GetWindowTextLengthA(g_logEdit);
	SendMessageA(g_logEdit, EM_SETSEL, (WPARAM) len, (LPARAM) len);
	std::string text = line;
	text += "\r\n";
	SendMessageA(g_logEdit, EM_REPLACESEL, FALSE, (LPARAM) text.c_str());
	// always scroll down to the latest line (see scrollLogToEnd)
	scrollLogToEnd();
	// reset to the default format for the lines that follow
	memset(&cf, 0, sizeof(cf));
	cf.cbSize = sizeof(cf);
	SendMessageA(g_logEdit, EM_SETCHARFORMAT, SCF_SELECTION, (LPARAM) &cf);
}

static void appendLog(const std::string &line) {
	appendLogGui(line);
	logFileLine(line);
}

static void setStatus(const char *text) {
	if (g_status)
		SendMessageA(g_status, SB_SETTEXTA, 0, (LPARAM) text);
}

/** find a rich edit control class so the log can carry bold colored
 * completion lines: msftedit (RichEdit 4.1) first, then riched20, riched32 */
static void computeLayout(size_t n); /** forward, defined in the chunk grid section */
static void rebuildPlatformCombo(); /** forward, defined in the combo helpers */

static void initRichEdit() {
	static const char *dlls[] = { "msftedit.dll", "riched20.dll", "riched32.dll" };
	static const char *classes[] = { "RICHEDIT50W", "RICHEDIT20A",
			"RICHEDIT20W", "RICHEDIT" };
	for (size_t d = 0; d < sizeof(dlls) / sizeof(dlls[0]) && !g_richClass;
			d++) {
		HMODULE mod = LoadLibraryA(dlls[d]);
		if (!mod)
			continue;
		for (size_t c = 0; c < sizeof(classes) / sizeof(classes[0])
				&& !g_richClass; c++) {
			WNDCLASSA wc;
			if (GetClassInfoA(mod, classes[c], &wc))
				g_richClass = classes[c];
		}
	}
	g_richEdit = (g_richClass != NULL);
}

/** reposition everything below the control rows: the chunk grid stretches
 * from g_gridTop down, the log toggle button row sits between the grid and
 * the log window (above the actual log console), the log window above the
 * "log to file" row, the file row above the status bar. The grid top hugs
 * the chunk row while the red warning is hidden and drops one row while
 * the warning is shown, so no dead band is left between the controls and
 * the segments; an unloaded chunk map collapses to its slim hint strip and
 * the log window takes the freed height. Called on every resize, on log
 * show/hide and on warning show/hide, so the whole bottom scales with the
 * window. */
static void layoutBottom(HWND hwnd) {
	RECT rc;
	GetClientRect(hwnd, &rc);
	const int statusH = 24;
	const int fileRowH = 26;
	int fileRowY = rc.bottom - statusH - fileRowH;
	if (g_logFileCheck)
		MoveWindow(g_logFileCheck, GRID_X, fileRowY + 3, 160, 20, TRUE);

	/** the warning row only exists while it is shown: the grid starts
	 * right below the chunk row (y 146) otherwise, one row lower with it */
	bool warnShown = g_simulWarning != NULL
			&& IsWindowVisible(g_simulWarning);
	g_gridTop = warnShown ? 166 : 146;
	if (warnShown) {
		int warnW = rc.right - 24;
		if (warnW < 100)
			warnW = 100;
		MoveWindow(g_simulWarning, GRID_X, g_gridTop - 24, warnW, 16, TRUE);
	}

	int availH = fileRowY - GRID_MARGIN - g_gridTop;
	if (availH < 40)
		availH = 40;
	/** an unloaded chunk map only needs its slim hint strip: the freed
	 * height goes to the log window, so no big empty area is left open
	 * between the controls and the log */
	bool mapEmpty = g_chunkStates.empty();
	int gridH = availH;
	if (g_logVisible && g_logEdit) {
		// the log toggle row and the log window share the space with the
		// grid: the log gets a bit under half of the usable space (or the
		// whole space the placeholder map frees up), never less than
		// LOG_MIN_H; the grid keeps whatever is left (min 40 px)
		int usable = availH - LOG_BTN_H - GRID_MARGIN;
		if (usable < 40)
			usable = 40;
		int logH;
		if (mapEmpty) {
			gridH = GRID_PLACEHOLDER_H;
			if (gridH > usable)
				gridH = usable;
			logH = usable - gridH;
		} else {
			logH = usable * 2 / 5;
			gridH = usable - logH;
		}
		if (logH < LOG_MIN_H) {
			logH = LOG_MIN_H;
			gridH = usable - logH;
			if (gridH < 40) {
				gridH = 40;
				logH = usable - gridH;
				if (logH < LOG_MIN_H)
					logH = LOG_MIN_H;
			}
		}
		int btnY = g_gridTop + gridH + GRID_MARGIN;
		int logTop = btnY + LOG_BTN_H + GRID_MARGIN;
		int w = rc.right - 24;
		if (w < 100)
			w = 100;
		/** the toggle button sits under the sectors, over the log console */
		MoveWindow(g_logButton, GRID_X, btnY, 110, LOG_BTN_H, TRUE);
		MoveWindow(g_logEdit, GRID_X, logTop, w, logH, TRUE);
	} else {
		// log hidden: the toggle row sits right above the file row; the
		// grid takes everything between the controls and the button, and
		// an unloaded map fills it (the centred hint reads as an empty
		// panel, not as leftover dead space)
		int btnY = fileRowY - GRID_MARGIN - LOG_BTN_H;
		if (!mapEmpty) {
			gridH = btnY - GRID_MARGIN - g_gridTop;
			if (gridH < 40)
				gridH = 40;
		}
		MoveWindow(g_logButton, GRID_X, btnY, 110, LOG_BTN_H, TRUE);
	}
	int gridW = rc.right - 12 - GRID_X;
	if (gridW < 100)
		gridW = 100;
	g_gridRect.left = GRID_X;
	g_gridRect.top = g_gridTop;
	g_gridRect.right = GRID_X + gridW;
	g_gridRect.bottom = g_gridTop + gridH;
	computeLayout(g_chunkStates.size());
	/** repaint the whole client area, not just the new grid rect: when the
	 * grid shrinks or moves, stale block pixels would otherwise stay where
	 * the grid used to be (the sectors appearing out of place) */
	InvalidateRect(hwnd, NULL, FALSE);
}

static void setLogVisible(bool visible) {
	g_logVisible = visible;
	ShowWindow(g_logEdit, visible ? SW_SHOWNORMAL : SW_HIDE);
	SetWindowTextA(g_logButton, visible ? "Log  \x96  hide" : "Log  \x96  show");
	layoutBottom(g_main);
	if (visible) {
		/** show the latest line right away: the log may have filled up
		 * while it was hidden, so jump to the bottom when it appears */
		scrollLogToEnd();
	}
}

/** reflow the top control rows with the client width: the device and the
 * platform dropdowns stretch up to the button column on the right edge
 * (run on row 1, stress on row 2), the PTX selector fills the backend row,
 * so resizing the window moves the elements into the extra space instead
 * of leaving it empty. Called on every resize and once at startup. */
static void layoutTop(HWND hwnd) {
	RECT rc;
	GetClientRect(hwnd, &rc);
	int w = rc.right;
	// the button column hugs the right edge; the dropdowns stretch up to
	// it with an 8 px gap
	int btnX = w - 12 - 100;
	int comboW = btnX - 8 - 72; /** from x 72 to the button column */
	if (comboW < 100)
		comboW = 100;
	if (g_deviceCombo)
		MoveWindow(g_deviceCombo, 72, 10, comboW, 300, TRUE);
	if (g_platformCombo)
		MoveWindow(g_platformCombo, 72, 38, comboW, 300, TRUE);
	if (g_runButton)
		MoveWindow(g_runButton, btnX, 9, 100, 24, TRUE);
	if (g_stressButton)
		MoveWindow(g_stressButton, btnX, 37, 100, 24, TRUE);
	// the PTX selector fills the backend row right of the "PTX:" label
	// (hidden for the other backends, so stretching it is harmless)
	if (g_cudaCombo) {
		int ptxW = w - 12 - 308;
		if (ptxW < 120)
			ptxW = 120;
		MoveWindow(g_cudaCombo, 308, 70, ptxW, 300, TRUE);
	}
}

static BackendKind selectedBackend() {
	if (SendMessage(g_radioCuda, BM_GETCHECK, 0, 0) == BST_CHECKED)
		return BACKEND_CUDA;
	if (SendMessage(g_radioRocm, BM_GETCHECK, 0, 0) == BST_CHECKED)
		return BACKEND_ROCM;
	if (SendMessage(g_radioVulkan, BM_GETCHECK, 0, 0) == BST_CHECKED)
		return BACKEND_VULKAN;
	return BACKEND_OPENCL;
}

static const char *backendName(BackendKind b) {
	switch (b) {
	case BACKEND_CUDA: return "CUDA";
	case BACKEND_ROCM: return "ROCm";
	case BACKEND_VULKAN: return "Vulkan";
	default: return "OpenCL";
	}
}

/** show the PTX era selector for CUDA, hide it for the other backends;
 * the device dropdown only applies to OpenCL (the other backends pick
 * their device in the platform dropdown), and the platform dropdown is
 * rebuilt for the selected backend's device list */
static void updateBackendSelectors() {
	BackendKind b = selectedBackend();
	ShowWindow(g_cudaLabel, b == BACKEND_CUDA ? SW_SHOWNORMAL : SW_HIDE);
	ShowWindow(g_cudaCombo, b == BACKEND_CUDA ? SW_SHOWNORMAL : SW_HIDE);
	EnableWindow(g_deviceCombo, b == BACKEND_OPENCL);
	rebuildPlatformCombo();
}

/** the red >4 cores warning is only shown while simultaneous chunks are
 * on and more than 4 cores are selected */
static void updateSimulWarning() {
	bool show = SendMessageA(g_simulCheck, BM_GETCHECK, 0, 0) == BST_CHECKED;
	if (show) {
		int sel = (int) SendMessageA(g_simulCores, CB_GETCURSEL, 0, 0);
		int cores = (int) SendMessageA(g_simulCores, CB_GETITEMDATA,
				(WPARAM) sel, 0);
		show = cores > 4;
	}
	ShowWindow(g_simulWarning, show ? SW_SHOWNORMAL : SW_HIDE);
	/** the warning row appears and disappears above the grid, so the grid
	 * top (and everything below it) shifts with it */
	if (g_main)
		layoutBottom(g_main);
}

/** number of simultaneous chunk workers: 1 when the checkbox is off,
 * otherwise the selected core count from the dropdown */
static int currentParallel() {
	if (SendMessageA(g_simulCheck, BM_GETCHECK, 0, 0) != BST_CHECKED)
		return 1;
	int sel = (int) SendMessageA(g_simulCores, CB_GETCURSEL, 0, 0);
	int cores = (int) SendMessageA(g_simulCores, CB_GETITEMDATA,
			(WPARAM) sel, 0);
	return cores > 0 ? cores : 1;
}

// ------------------------------------------------------------- chunk grid

static void hideChunkPopup(); /** forward, defined in the popup section */

/** currently selected chunk size in MB from the dropdown */
static int currentChunkMB() {
	int sel = (int) SendMessageA(g_chunkCombo, CB_GETCURSEL, 0, 0);
	int mb = (int) SendMessageA(g_chunkCombo, CB_GETITEMDATA, (WPARAM) sel, 0);
	return mb > 0 ? mb : CHUNK_SIZE_DEFAULT;
}

/**
 * Pick a block size so that n blocks fit into the current grid rect, defrag
 * style. Bigger chunks -> fewer, bigger blocks; smaller chunks -> more,
 * smaller ones. The grid rect comes from layoutBottom(), so the block map
 * scales with the window size.
 */
static void computeLayout(size_t n) {
	static const int cellSizes[] = { 24, 18, 14, 10, 7, 5, 3, 2 };
	const size_t nSizes = sizeof(cellSizes) / sizeof(cellSizes[0]);
	g_layout.cell = 0;
	g_layout.gap = 0;
	g_layout.cols = 0;
	g_layout.rows = 0;
	if (n == 0)
		return;
	int availW = g_gridRect.right - g_gridRect.left;
	int availH = g_gridRect.bottom - g_gridRect.top - LEGEND_H;
	if (availW < 10)
		availW = 10;
	if (availH < 10)
		availH = 10;
	for (size_t i = 0; i < nSizes; i++) {
		int cell = cellSizes[i];
		int gap = (cell >= 10) ? 3 : 2;
		int cols = (availW + gap) / (cell + gap);
		int rows = (int) ((n + cols - 1) / cols);
		if (rows * (cell + gap) - gap <= availH) {
			g_layout.cell = cell;
			g_layout.gap = gap;
			g_layout.cols = cols;
			g_layout.rows = rows;
			return;
		}
	}
	// fallback: smallest blocks, grid may need more room than available
	int cell = cellSizes[nSizes - 1];
	int gap = 2;
	int cols = (availW + gap) / (cell + gap);
	g_layout.cell = cell;
	g_layout.gap = gap;
	g_layout.cols = cols;
	g_layout.rows = (int) ((n + cols - 1) / cols);
}

/** vertical offset of the block map inside the grid rect: the map is
 * centred in the space left under the legend, so a short map (few large
 * chunks) does not hug the top edge with dead space below it */
static int gridOffsetY() {
	int availH = g_gridRect.bottom - g_gridRect.top - LEGEND_H;
	int blockH = g_layout.rows * (g_layout.cell + g_layout.gap) - g_layout.gap;
	int off = (availH - blockH) / 2;
	return off > 0 ? off : 0;
}

/** schedule a repaint of the grid area */
static void redrawGrid() {
	if (!g_main)
		return;
	InvalidateRect(g_main, &g_gridRect, FALSE);
}

/** devices of one backend, empty when the backend is not present */
static std::vector<BackendDeviceInfo> backendDevices(BackendKind kind);

/** global memory in bytes of the device the current selection points at,
 * 0 when nothing usable is selected. The non-OpenCL backends pick their
 * device in the platform dropdown (its list is that backend's devices),
 * OpenCL uses the platform + device dropdowns. */
static unsigned long long selectedDeviceMem() {
	unsigned long long deviceMem = 0;
	BackendKind backend = selectedBackend();
	int p = (int) SendMessageA(g_platformCombo, CB_GETCURSEL, 0, 0);
	if (backend != BACKEND_OPENCL) {
		// the platform dropdown lists this backend's devices
		if (p != CB_ERR && p < (int) g_backendDevs[backend].size())
			return g_backendDevs[backend][p].globalMem;
		if (!g_backendDevs[backend].empty())
			return g_backendDevs[backend][0].globalMem;
		return 0;
	}
	int d = (int) SendMessageA(g_deviceCombo, CB_GETCURSEL, 0, 0);
	if (p != CB_ERR && d != CB_ERR && p < (int) g_platforms.size()) {
		const PlatformEntry &pe = g_platforms[p];
		if (d < (int) pe.devices.size())
			deviceMem = pe.devices[d].globalMem;
	}
	return deviceMem;
}

/** free device memory in bytes of the selected device, 0 when the backend
 * cannot query it or nothing usable is selected. Only the ROCm device list
 * carries it (hipMemGetInfo in enumerate()); the CUDA query needs a current
 * context and enumerate() stays side effect free, OpenCL and Vulkan have no
 * free memory API at all. The chunk map plans over the total then, exactly
 * like those backends budget their run. */
static unsigned long long selectedDeviceFreeMem() {
	BackendKind backend = selectedBackend();
	int p = (int) SendMessageA(g_platformCombo, CB_GETCURSEL, 0, 0);
	if (backend != BACKEND_OPENCL) {
		if (p != CB_ERR && p < (int) g_backendDevs[backend].size())
			return g_backendDevs[backend][p].freeMem;
		if (!g_backendDevs[backend].empty())
			return g_backendDevs[backend][0].freeMem;
	}
	return 0;
}

/** CL_DEVICE_MAX_MEM_ALLOC_SIZE of the selected OpenCL device in MB, 0
 * when unknown (nothing selected, or a non-OpenCL backend where the
 * per-buffer cap does not apply). The chunk dropdown stays below this so
 * the engine never has to clamp a size the user picked. */
static unsigned long long selectedDeviceMaxAllocMB() {
	if (selectedBackend() != BACKEND_OPENCL)
		return 0;
	int p = (int) SendMessageA(g_platformCombo, CB_GETCURSEL, 0, 0);
	int d = (int) SendMessageA(g_deviceCombo, CB_GETCURSEL, 0, 0);
	if (p != CB_ERR && d != CB_ERR && p < (int) g_platforms.size()) {
		const PlatformEntry &pe = g_platforms[p];
		if (d < (int) pe.devices.size())
			return pe.devices[d].maxAllocMem >> 20;
	}
	return 0;
}

/** rebuild the chunk size dropdown: 16 MB upwards in *2 steps, the largest
 * entry reaching half of the selected device's VRAM (and no OpenCL device's
 * maximum buffer size); unknown device memory falls back to a fixed list.
 * The previous selection is kept when its size is still offered, otherwise
 * the entry closest to the default is picked. */
static void rebuildChunkCombo() {
	int keepMB = currentChunkMB();
	SendMessageA(g_chunkCombo, CB_RESETCONTENT, 0, 0);
	unsigned long long mem = selectedDeviceMem();
	std::vector<int> sizes;
	if (mem > 0) {
		unsigned long long maxMB = mem / 2 / (1024ull * 1024ull);
		/** OpenCL devices cap a single buffer at CL_DEVICE_MAX_MEM_ALLOC_SIZE;
		 * chunks beyond that would be clamped by the engine, so the
		 * dropdown simply does not offer them */
		unsigned long long maxAllocMB = selectedDeviceMaxAllocMB();
		if (maxAllocMB > 0 && maxAllocMB < maxMB)
			maxMB = maxAllocMB;
		for (int mb = 16; mb <= 65536 && (unsigned long long) mb <= maxMB;
				mb *= 2)
			sizes.push_back(mb);
	}
	if (sizes.empty())
		for (size_t i = 0; i <
				sizeof(CHUNK_SIZES_FALLBACK) / sizeof(CHUNK_SIZES_FALLBACK[0]);
				i++)
			sizes.push_back(CHUNK_SIZES_FALLBACK[i]);
	int sel = -1;
	for (size_t i = 0; i < sizes.size(); i++) {
		int idx = (int) SendMessageA(g_chunkCombo, CB_ADDSTRING, 0,
				(LPARAM) (std::to_string(sizes[i]) + " MB").c_str());
		SendMessageA(g_chunkCombo, CB_SETITEMDATA, idx, sizes[i]);
		if (sizes[i] == keepMB)
			sel = idx;
	}
	if (sel < 0) {
		// closest entry to the default chunk size
		int best = 0;
		for (size_t i = 1; i < sizes.size(); i++) {
			int dBest = abs(sizes[best] - CHUNK_SIZE_DEFAULT);
			int dI = abs(sizes[i] - CHUNK_SIZE_DEFAULT);
			if (dI < dBest)
				best = (int) i;
		}
		sel = best;
	}
	SendMessageA(g_chunkCombo, CB_SETCURSEL, sel, 0);
}

/**
 * (Re)build the chunk map for the selected device and chunk size:
 * all blocks start disabled (gray), results are cleared.
 */
static void rebuildGrid() {
	hideChunkPopup();
	rebuildChunkCombo();
	size_t n = 0;
	g_partialMB = 0;
	unsigned long long deviceMem = selectedDeviceMem();
	if (deviceMem > 0) {
		/** 64 bit: "unsigned long" is 32 bit on Windows, so the size
		 * wrapped to zero at 4096 MB chunks and the map came back empty */
		uint64_t mSIZE =
				(uint64_t) currentChunkMB() * (1024ull * 1024ull);
		if (mSIZE > 1) {
			// same fill model as the backends: budget over the free VRAM
			// when the device reports it (ROCm does), otherwise over the
			// total, minus the reserved headroom (total/8, minimum
			// 256 MB) - the map plans what the run will actually
			// allocate instead of claiming the whole card
			unsigned long long budget = deviceMem;
			unsigned long long freeMem = selectedDeviceFreeMem();
			if (freeMem > 0 && freeMem < budget)
				budget = freeMem;
			unsigned long long headroom = vramHeadroomBytes(deviceMem);
			unsigned long long budgetBytes =
					budget > headroom ? budget - headroom : 0;
			/** OpenCL: the run fills the smaller of the headroom
			 * estimate and the DXGI dedicated-VRAM budget (the engine
			 * budgets exactly that), so the map plans the same - the
			 * desktop's share shows up as a shorter map instead of
			 * chunks the driver later evicts */
			if (selectedBackend() == BACKEND_OPENCL) {
				unsigned long long dxgiBudget =
						dxgiDedicatedBudget(deviceMem);
				if (dxgiBudget > 0 && dxgiBudget < budgetBytes)
					budgetBytes = dxgiBudget;
			}
			/** uneven last chunk: the shared plan formula
			 * (VramPolicy.hpp) turns the budget remainder into a
			 * smaller final block - the map shows exactly what the
			 * run will allocate */
			unsigned long long partialPlan = 0;
			n = vramPlanChunks(budgetBytes, mSIZE, &partialPlan);
			g_partialMB = partialPlan > 0
					? (unsigned) (partialPlan >> 20) : 0;
			if (n > 100000) {
				n = 100000; // sanity cap
				g_partialMB = 0;
			}
		}
	}
	g_chunkStates.assign(n, CS_IDLE);
	g_chunkResults.assign(n, ChunkResult());
	computeLayout(n);
	redrawGrid();
	/** the grid/log split depends on whether a map is loaded (the
	 * placeholder strip frees its height to the log), so the bottom
	 * layout re-runs whenever the chunk states change */
	if (g_main)
		layoutBottom(g_main);
}

static void drawLegend(HDC hdc, int y) {
	static const char *labels[4] = { "waiting", "running", "OK", "FAILED" };
	/** bitmap-local coords (see drawGrid): the legend starts at the
	 * left edge of the grid bitmap, not at the client margin */
	int x = 0;
	HGDIOBJ oldFont = SelectObject(hdc, g_uiFont);
	SetBkMode(hdc, TRANSPARENT);
	SetTextColor(hdc, RGB(60, 60, 60));
	for (int i = 0; i < 4; i++) {
		HGDIOBJ oldBrush = SelectObject(hdc, g_chunkBrushes[i]);
		Rectangle(hdc, x, y + 2, x + 11, y + 13);
		SelectObject(hdc, oldBrush);
		RECT tr = { x + 15, y, x + 15 + 80, y + 16 };
		DrawTextA(hdc, labels[i], -1, &tr, DT_LEFT | DT_SINGLELINE | DT_VCENTER);
		x += 100;
	}
	SelectObject(hdc, oldFont);
}

/** paint all chunk blocks plus the legend into hdc (bitmap-local coords:
 * WM_PAINT hands over a double buffer whose origin is the top-left of the
 * grid rect, so blocks are placed relative to it, not in client coords) */
static void drawGrid(HDC hdc) {
	const int left = 0;
	const int top = 0;
	const int bottom = g_gridRect.bottom - g_gridRect.top;
	const int width = g_gridRect.right - g_gridRect.left;
	if (g_chunkStates.empty()) {
		HGDIOBJ oldFont = SelectObject(hdc, g_uiFont);
		SetBkMode(hdc, TRANSPARENT);
		SetTextColor(hdc, RGB(110, 110, 110));
		RECT tr = { left, top, width, bottom };
		DrawTextA(hdc, "No chunk map yet - pick a device and run a test", -1,
				&tr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
		SelectObject(hdc, oldFont);
		return;
	}
	HPEN pen = (g_layout.cell >= 5) ? g_chunkPen
			: (HPEN) GetStockObject(NULL_PEN);
	const int offY = gridOffsetY();
	for (size_t i = 0; i < g_chunkStates.size(); i++) {
		int row = (int) (i / g_layout.cols);
		int col = (int) (i % g_layout.cols);
		int x = left + col * (g_layout.cell + g_layout.gap);
		int y = top + offY + row * (g_layout.cell + g_layout.gap);
		/** the uneven final block: drawn at its share of the cell
		 * width, so the map shows the budget remainder instead of a
		 * full sized last block */
		int w = g_layout.cell;
		if (g_partialMB > 0 && i + 1 == g_chunkStates.size()) {
			unsigned long long chunkMB =
					(unsigned long long) currentChunkMB();
			w = chunkMB > 0
					? (int) ((unsigned long long) g_layout.cell
							* g_partialMB / chunkMB)
					: g_layout.cell;
			if (w < 2)
				w = 2;
		}
		HGDIOBJ oldBrush = SelectObject(hdc, g_chunkBrushes[g_chunkStates[i]]);
		HGDIOBJ oldPen = SelectObject(hdc, pen);
		RoundRect(hdc, x, y, x + w, y + g_layout.cell, 3, 3);
		SelectObject(hdc, oldBrush);
		SelectObject(hdc, oldPen);
	}
	// legend under the blocks when there is room
	int legendY = top + offY
			+ g_layout.rows * (g_layout.cell + g_layout.gap) + 4;
	if (legendY + 14 <= bottom)
		drawLegend(hdc, legendY);
}

// -------------------------------------------------------- chunk detail popup

static void hideChunkPopup() {
	if (g_popup)
		ShowWindow(g_popup, SW_HIDE);
}

static LRESULT CALLBACK popupProc(HWND h, UINT msg, WPARAM wParam,
		LPARAM lParam) {
	switch (msg) {
	case WM_LBUTTONDOWN:
		ShowWindow(h, SW_HIDE);
		return 0;
	case WM_KILLFOCUS:
		ShowWindow(h, SW_HIDE);
		return 0;
	case WM_PAINT: {
		PAINTSTRUCT ps;
		HDC hdc = BeginPaint(h, &ps);
		RECT rc;
		GetClientRect(h, &rc);
		FillRect(hdc, &rc, (HBRUSH) (COLOR_BTNFACE + 1));
		// inset text area
		RECT tr = rc;
		InflateRect(&tr, -10, -8);
		SetBkMode(hdc, TRANSPARENT);
		HGDIOBJ oldFont = SelectObject(hdc, g_uiFont);
		DrawTextA(hdc, g_popupText.c_str(), -1, &tr,
				DT_LEFT | DT_TOP | DT_WORDBREAK);
		SelectObject(hdc, oldFont);
		DrawEdge(hdc, &rc, BDR_RAISEDOUTER | BDR_RAISEDINNER, BF_RECT);
		EndPaint(h, &ps);
		return 0;
	}
	default:
		return DefWindowProcA(h, msg, wParam, lParam);
	}
}

/** detail text shown when a chunk block is clicked */
static std::string formatChunkDetail(const ChunkResult &r) {
	char buf[160];
	std::string s;
	s += "Chunk ";
	s += std::to_string(r.index);
	s += "   ";
	s += std::to_string(r.startMB);
	s += " - ";
	s += std::to_string(r.endMB);
	s += " MB\n";
	if (r.phase == CHUNK_STARTED) {
		// the chunk is being benchmarked right now, there is no result yet
		s += "Status:     pending";
		return s;
	}
	if (r.speedGbs > 0) {
		snprintf(buf, sizeof(buf), "Speed:      %.2f GByte/s\n", r.speedGbs);
		s += buf;
	} else {
		s += "Speed:      n/a\n";
	}
	snprintf(buf, sizeof(buf), "CRC:        0x%08x (expected 0x%08x)\n", r.crc,
			r.expectedCrc);
	s += buf;
	if (r.artifacts > 0) {
		snprintf(buf, sizeof(buf), "Artifacts:  %u words (first @ word %u)\n",
				(unsigned) r.artifacts, (unsigned) r.firstBadWord);
		s += buf;
	} else {
		s += "Artifacts:  none\n";
	}
	if (!r.error.empty()) {
		s += "Error:      ";
		s += r.error;
		s += "\n";
	}
	s += r.ok ? "Status:     OK" : "Status:     FAILED";
	return s;
}

/** show the detail popup near the clicked block (client coords x,y) */
static void showChunkPopup(int x, int y, const ChunkResult &r) {
	const int POPUP_W = 340;
	const int POPUP_H = 160;
	if (!g_popup) {
		WNDCLASSA wc;
		memset(&wc, 0, sizeof(wc));
		wc.lpfnWndProc = popupProc;
		wc.hInstance = (HINSTANCE) GetWindowLongPtrA(g_main, GWLP_HINSTANCE);
		wc.hCursor = LoadCursor(NULL, IDC_ARROW);
		wc.hbrBackground = (HBRUSH) (COLOR_BTNFACE + 1);
		wc.lpszClassName = "poclmembenchChunkPopup";
		RegisterClassA(&wc);
		g_popup = CreateWindowExA(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
				wc.lpszClassName, NULL, WS_POPUP, 0, 0, POPUP_W, POPUP_H, NULL,
				NULL, wc.hInstance, NULL);
		if (!g_popup)
			return;
	}
	g_popupText = formatChunkDetail(r);

	// position next to the click, kept inside the screen
	POINT pt = { x, y };
	ClientToScreen(g_main, &pt);
	int sx = pt.x + 14;
	int sy = pt.y + 8;
	int sw = GetSystemMetrics(SM_CXSCREEN);
	int sh = GetSystemMetrics(SM_CYSCREEN);
	if (sx + POPUP_W > sw)
		sx = sw - POPUP_W;
	if (sy + POPUP_H > sh)
		sy = sh - POPUP_H;
	if (sx < 0)
		sx = 0;
	if (sy < 0)
		sy = 0;
	MoveWindow(g_popup, sx, sy, POPUP_W, POPUP_H, TRUE);
	ShowWindow(g_popup, SW_SHOWNOACTIVATE);
}

// ------------------------------------------------------- engine output capture

/**
 * std::streambuf that turns everything the engine writes into log lines and
 * posts them to the GUI window. Every completed line owns a heap copy handed
 * to the window via WM_APP_LOG.
 */
class LogStreamBuf : public std::streambuf {
public:
	void attach(HWND window) {
		hwnd = window;
	}

protected:
	int_type overflow(int_type c) override {
		if (c == traits_type::eof()) {
			flushLine();
			return c;
		}
		char ch = (char) c;
		if (ch == '\n') {
			flushLine();
		} else {
			pending.push_back(ch);
		}
		return c;
	}

	int_type sync() override {
		flushLine();
		return 0;
	}

private:
	void flushLine() {
		if (pending.empty())
			return;
		if (pending[pending.size() - 1] == '\r')
			pending.erase(pending.size() - 1);
		std::string line(pending);
		pending.clear();
		logFileLine(line);
		if (hwnd) {
			std::string *copy = new std::string(line);
			PostMessageA(hwnd, WM_APP_LOG, 0, (LPARAM) copy);
		}
	}

	HWND hwnd = NULL;
	std::string pending;
};

// ------------------------------------------------------------- worker threads

struct BenchJob {
	HWND hwnd;
	int platform;
	int device;
	std::string deviceName; /** OpenCL device name, for CUDA/ROCm mapping */
	BackendKind backend;
	int chunkMB;
	int repeats;
	/** 1 = sequential chunks, >1 = one worker per chunk */
	int parallel;
	/** CUDA PTX era selection: 0 = auto (full ladder, newest first),
	 * 1..3 = fixed rung (see CUDA_PTX_* constants) */
	int ptxRung;
	/** device index of the selected backend, taken from the platform
	 * dropdown (which lists that backend's devices); -1 = map from the
	 * OpenCL device name as a fallback */
	int backendDevice;
	/** stress test: continuous fill+verify passes until stopped */
	bool stress;
};

/**
 * Map the OpenCL device selected in the dropdown to a device index of the
 * CUDA/ROCm backend by name, fallback to the first device of that backend.
 */
/** devices of one backend, empty when the backend is not present */
static std::vector<BackendDeviceInfo> backendDevices(BackendKind kind) {
	std::vector<BackendDeviceInfo> list;
	if (kind == BACKEND_CUDA)
		list = cudaBackend::enumerate();
	else if (kind == BACKEND_ROCM)
		list = rocmBackend::enumerate();
	else if (kind == BACKEND_VULKAN)
		list = vulkanBackend::enumerate();
	return list;
}

static int mapDeviceIndex(BackendKind kind, const std::string &name) {
	std::vector<BackendDeviceInfo> list = backendDevices(kind);
	for (size_t i = 0; i < list.size(); i++)
		if (list[i].name == name)
			return (int) i;
	return list.empty() ? -1 : 0;
}

/** benchmark worker: runs the selected backend and streams its output to the GUI */
static DWORD WINAPI benchThread(LPVOID param) {
	std::unique_ptr<BenchJob> job(static_cast<BenchJob *> (param));
	LogStreamBuf buf;
	buf.attach(job->hwnd);
	HWND hwnd = job->hwnd;

	// per chunk observer shared by all backends, drives the VRAM grid
	ChunkObserver observer = [hwnd](const ChunkResult &r) {
		if (r.phase == CHUNK_STARTED) {
			// send the chunk metadata (index, MB range) along with the start
			// so the detail popup can show it as "pending" while it runs
			PostMessageA(hwnd, WM_APP_CHUNKSTART, r.index,
					(LPARAM) new ChunkResult(r));
		} else {
			PostMessageA(hwnd, WM_APP_CHUNKDONE, r.index,
					(LPARAM) new ChunkResult(r));
		}
		// returning false tells the backend to stop before the next chunk
		return !g_stopRequested.load();
	};

	{
		std::ostream os(&buf);
		try {
			int result = 1;
			/** host RAM guard: every worker holds one chunk-sized
			 * readback buffer and the run keeps a chunk-sized reference
			 * on the host, so with huge chunks many workers can commit
			 * more RAM than the machine has and the system starts paging
			 * - cap the workers so the run stays in physical memory */
			{
				unsigned long long avail = hostAvailBytes();
				unsigned long long chunkBytes =
						(unsigned long long) job->chunkMB
								* 1024ull * 1024ull;
				if (avail > 0 && chunkBytes > 0 && job->parallel > 1) {
					unsigned long long guard = avail / 4;
					if (guard < (512ull << 20))
						guard = 512ull << 20;
					unsigned long long forReadback =
							avail > guard + chunkBytes
									? avail - guard - chunkBytes : 0;
					size_t maxByRam = forReadback / chunkBytes;
					if (maxByRam < 1)
						maxByRam = 1;
					if (job->parallel > (int) maxByRam) {
						os << "WARNING: " << job->parallel
								<< " simultaneous chunks x "
								<< job->chunkMB
								<< " MB readback buffers plus the reference"
								   " would exceed the available RAM ("
								<< avail / (1024ull * 1024ull)
								<< " MB free); capping to " << maxByRam
								<< " worker(s)" << std::endl;
						job->parallel = (int) maxByRam;
					}
				}
			}
			if (job->backend == BACKEND_CUDA) {
				// the platform dropdown picked the CUDA device directly
				int idx = job->backendDevice >= 0 ? job->backendDevice
						: mapDeviceIndex(BACKEND_CUDA, job->deviceName);
				if (idx < 0)
					os << "FAILED (no CUDA device found)" << std::endl;
				else
					result = cudaBackend::run(idx, job->chunkMB, job->repeats,
							os, observer, job->parallel, job->ptxRung,
							job->stress);
			} else if (job->backend == BACKEND_ROCM) {
				// the platform dropdown picked the ROCm agent directly
				int idx = job->backendDevice >= 0 ? job->backendDevice
						: mapDeviceIndex(BACKEND_ROCM, job->deviceName);
				if (idx < 0)
					os << "FAILED (no ROCm device found)" << std::endl;
				else
					result = rocmBackend::run(idx, job->chunkMB, job->repeats,
							os, observer, 0, job->parallel, job->stress);
			} else if (job->backend == BACKEND_VULKAN) {
				int idx = job->backendDevice >= 0 ? job->backendDevice
						: mapDeviceIndex(BACKEND_VULKAN, job->deviceName);
				if (idx < 0)
					os << "FAILED (no Vulkan device found)" << std::endl;
				else
					result = vulkanBackend::run(idx, job->chunkMB,
							job->repeats, os, observer, 0,
							job->parallel, job->stress);
			} else {
				OclEngine engine(job->platform, job->device, os);
				engine.setChunkObserver(observer);
				os << "Selected device: " << engine.deviceName() << " ("
						<< engine.globalMemory() / (1024ull * 1024ull * 1024ull)
						<< " GB global memory)" << std::endl;
				engine.clinfo(os);
				result = engine.RunBench1("membench_write", job->chunkMB,
						job->repeats, job->parallel, job->stress);
			}
			PostMessageA(hwnd, WM_APP_DONE, result, 0);
		} catch (const std::exception &e) {
			os << "ERROR: " << e.what() << std::endl;
			PostMessageA(hwnd, WM_APP_DONE, 1, 0);
		} catch (...) {
			os << "ERROR: unknown exception" << std::endl;
			PostMessageA(hwnd, WM_APP_DONE, 1, 0);
		}
	}
	{
		std::lock_guard<std::mutex> lk(g_logFileMutex);
		g_logFile.close();
	}
	return 0;
}

/** probe result of the non OpenCL backends: device lists and the running
 * versions, enumerated off the UI thread and handed to the message loop */
struct BackendProbeResult {
	std::vector<BackendDeviceInfo> cuda;
	std::vector<BackendDeviceInfo> rocm;
	std::vector<BackendDeviceInfo> vulkan;
	int cudaDriverVersion; /** 0 = unknown */
	std::string rocmVersion;
	BackendProbeResult() : cudaDriverVersion(0) {
	}
};

/** OpenCL enumeration + backend probing run off the UI thread */
static DWORD WINAPI enumThread(LPVOID param) {
	(void) param;
	std::vector<PlatformEntry> *box =
			new std::vector<PlatformEntry>(OclEngine::enumeratePlatforms());
	PostMessageA(g_main, WM_APP_PLATFORMS, 0, (LPARAM) box);
	// probe the non OpenCL backends (driver calls, keep them off the UI thread)
	BackendProbeResult *probe = new BackendProbeResult;
	int flags = 0;
	if (cudaBackend::available()) {
		flags |= 1;
		probe->cuda = cudaBackend::enumerate();
		probe->cudaDriverVersion = cudaBackend::driverVersion();
	} else {
		// say why the CUDA radio stays disabled, so an unusual card
		// (e.g. a CMP 170HX on a patched driver) is diagnosable from
		// the log instead of just showing a greyed out button
		std::string why = cudaBackend::unavailableReason();
		if (!why.empty()) {
			std::string *note =
					new std::string("CUDA backend unavailable: " + why);
			PostMessageA(g_main, WM_APP_BACKENDNOTE, 0, (LPARAM) note);
		}
	}
	if (rocmBackend::available()) {
		flags |= 2;
		probe->rocm = rocmBackend::enumerate();
		probe->rocmVersion = rocmBackend::versionString();
	}
	if (vulkanBackend::available()) {
		flags |= 4;
		probe->vulkan = vulkanBackend::enumerate();
	}
	PostMessageA(g_main, WM_APP_BACKENDS, flags, (LPARAM) probe);
	return 0;
}

// ------------------------------------------------------------- combo helpers

static void fillDeviceCombo(int platformIdx) {
	SendMessageA(g_deviceCombo, CB_RESETCONTENT, 0, 0);
	if (platformIdx < 0 || platformIdx >= (int) g_platforms.size())
		return;
	const PlatformEntry &pe = g_platforms[platformIdx];
	int sel = 0;
	for (size_t i = 0; i < pe.devices.size(); i++) {
		const DeviceEntry &de = pe.devices[i];
		std::string label = de.name + " (" + (de.type == CL_DEVICE_TYPE_GPU ? "GPU" :
				de.type == CL_DEVICE_TYPE_CPU ? "CPU" : "other") + ", "
				+ std::to_string(de.globalMem / (1024ull * 1024ull)) + " MB)";
		int idx = (int) SendMessageA(g_deviceCombo, CB_ADDSTRING, 0,
				(LPARAM) label.c_str());
		if ((int) i == sel) {
			SendMessageA(g_deviceCombo, CB_SETCURSEL, idx, 0);
		}
	}
	EnableWindow(g_deviceCombo, !pe.devices.empty());
}

/** CUDA driver version (e.g. 12060) as "CUDA 12.6", empty when unknown */
static std::string cudaVersionLabel() {
	if (g_cudaDriverVersion <= 0)
		return std::string();
	char buf[32];
	snprintf(buf, sizeof(buf), "CUDA %d.%d", g_cudaDriverVersion / 1000,
			(g_cudaDriverVersion % 1000) / 10);
	return std::string(buf);
}

/** (re)fill the platform dropdown for the selected backend:
 * - OpenCL: the OpenCL platforms (with their version)
 * - CUDA/ROCm/Vulkan: that backend's devices, each entry carrying the
 *   running backend's version (CUDA driver / ROCm runtime), so the GPU
 *   and the stack it runs on are visible in one place
 * The device dropdown only applies to OpenCL; the other backends pick
 * their device here. */
static void rebuildPlatformCombo() {
	BackendKind backend = selectedBackend();
	SendMessageA(g_platformCombo, CB_RESETCONTENT, 0, 0);
	SendMessageA(g_deviceCombo, CB_RESETCONTENT, 0, 0);
	if (backend == BACKEND_OPENCL) {
		for (size_t i = 0; i < g_platforms.size(); i++) {
			const PlatformEntry &pe = g_platforms[i];
			/** the platform entry shows just the driver the platform
			 * runs ("OpenCL 2.1 AMD-APP 3679", i.e. the platform version
			 * with the build parentheses stripped), so the window can
			 * stay thin; the device dropdown picks the GPU */
			std::string label;
			for (size_t c = 0; c < pe.version.size(); c++)
				if (pe.version[c] != '(' && pe.version[c] != ')')
					label += pe.version[c];
			if (label.empty())
				label = pe.name + " (" + pe.vendor + ")";
			SendMessageA(g_platformCombo, CB_ADDSTRING, 0,
					(LPARAM) label.c_str());
		}
		if (!g_platforms.empty()) {
			SendMessageA(g_platformCombo, CB_SETCURSEL, 0, 0);
			fillDeviceCombo(0);
			EnableWindow(g_deviceCombo, TRUE);
			EnableWindow(g_runButton, TRUE);
			setStatus("Ready");
			rebuildGrid();
		} else {
			// no OpenCL platform: a present CUDA/ROCm/Vulkan backend can
			// still run the test, so keep Run enabled when the probe found
			// one; the device dropdown stays empty for OpenCL
			EnableWindow(g_deviceCombo, FALSE);
			EnableWindow(g_runButton, (g_backendFlags & 7) != 0);
			setStatus("No OpenCL platforms found");
		}
		return;
	}
	// non-OpenCL backend: its device list, with the running version
	std::vector<BackendDeviceInfo> &list = g_backendDevs[backend];
	std::string ver = backend == BACKEND_CUDA ? cudaVersionLabel()
			: (backend == BACKEND_ROCM && !g_rocmVersion.empty()
					? "ROCm " + g_rocmVersion : std::string());
	for (size_t i = 0; i < list.size(); i++) {
		std::string label = list[i].name + " (";
		if (!ver.empty())
			label += ver + ", ";
		label += std::to_string(list[i].globalMem / (1024ull * 1024ull))
				+ " MB)";
		SendMessageA(g_platformCombo, CB_ADDSTRING, 0,
				(LPARAM) label.c_str());
	}
	if (!list.empty())
		SendMessageA(g_platformCombo, CB_SETCURSEL, 0, 0);
	EnableWindow(g_deviceCombo, FALSE); /** the platform list picks the device */
	EnableWindow(g_runButton, !list.empty());
	setStatus(list.empty() ? "No devices for this backend" : "Ready");
	rebuildGrid();
}

// ----------------------------------------------------------------- run logic

/** start a benchmark (stress == false) or the stress test (true): both
 * run until the backend finished or the Stop button is pressed */
static void startBenchmark(bool stress) {
	if (g_running)
		return;
	int p = (int) SendMessageA(g_platformCombo, CB_GETCURSEL, 0, 0);
	int d = (int) SendMessageA(g_deviceCombo, CB_GETCURSEL, 0, 0);
	BackendKind backend = selectedBackend();
	if ((p == CB_ERR || d == CB_ERR) && backend == BACKEND_OPENCL) {
		// OpenCL needs an explicit device; the other backends fall back to
		// their first device when nothing is selected
		setStatus("Select a platform and a device first");
		return;
	}
	int chunkSel = (int) SendMessageA(g_chunkCombo, CB_GETCURSEL, 0, 0);
	int chunkMB = (int) SendMessageA(g_chunkCombo, CB_GETITEMDATA,
			(WPARAM) chunkSel, 0);
	if (chunkMB <= 0)
		chunkMB = CHUNK_SIZE_DEFAULT;

	// simultaneous chunks unchecked = the standard sequential behaviour,
	// one chunk at a time; checked = the selected number of chunks run at
	// the same time, one worker per chunk
	int parallel = currentParallel();

	g_running = true;
	g_stopRequested = false;
	// the run button doubles as the Stop button while the test runs; the
	// stress button is start-only and waits for the current run to end
	SetWindowTextA(g_runButton, "Stop");
	EnableWindow(g_stressButton, FALSE);
	/** the log window stays as it is while the test runs; it pops up with
	 * the result when the test finishes (WM_APP_DONE) */
	setStatus(stress ? "Running stress test..." : "Running benchmark...");

	// the selected device's name: OpenCL maps the platform + device
	// dropdowns onto the CUDA/ROCm device lists by name; the other
	// backends pick their device in the platform dropdown directly, whose
	// index then is the device index. p/d are CB_ERR (-1) when nothing is
	// selected, so both need a lower bound check before indexing.
	std::string deviceName;
	if (backend == BACKEND_OPENCL) {
		if (p >= 0 && d >= 0 && p < (int) g_platforms.size()
				&& d < (int) g_platforms[p].devices.size())
			deviceName = g_platforms[p].devices[d].name;
	} else if (p >= 0 && p < (int) g_backendDevs[backend].size())
		deviceName = g_backendDevs[backend][p].name;

	appendLog("================================================================");
	appendLog(std::string(stress ? "Stress test: " : "Run: ")
			+ "backend " + backendName(backend)
			+ (deviceName.empty()
					? ", device (none selected)"
					: ", device " + deviceName)
			+ ", chunk " + std::to_string(chunkMB) + " MB, repeats "
			+ std::to_string(BENCH_REPEATS) + ", "
			+ (parallel > 1
					? "simultaneous chunks (" + std::to_string(parallel)
							+ " workers)"
					: "sequential chunks"));

	// reset the chunk map to "waiting" for the new run
	rebuildGrid();

	// console log mirror: one file per run in the folder the program was
	// started from, but only when the "Log to file" checkbox is checked -
	// unchecked, no log files are created at all
	bool logToFile =
			SendMessageA(g_logFileCheck, BM_GETCHECK, 0, 0) == BST_CHECKED;
	{
		std::lock_guard<std::mutex> lk(g_logFileMutex);
		if (g_logFile.is_open())
			g_logFile.close();
		if (logToFile) {
			time_t now = time(NULL);
			struct tm tmv;
			localtime_s(&tmv, &now);
			char stamp[32];
			snprintf(stamp, sizeof(stamp), "%04d-%02d-%02d_%02d%02d%02d",
					tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
					tmv.tm_hour, tmv.tm_min, tmv.tm_sec);
			std::string path = std::string("poclmembench_") + stamp
					+ ".log";
			g_logFile.open(path.c_str());
		}
	}
	if (g_logFile.is_open()) {
		logFileLine("poclmembench " + std::to_string(poclmembench_VERSION_MAJOR)
				+ "." + std::to_string(poclmembench_VERSION_MINOR)
				+ " log");
		time_t now = time(NULL);
		struct tm tmv;
		localtime_s(&tmv, &now);
		char when[32];
		snprintf(when, sizeof(when), "%04d-%02d-%02d %02d:%02d:%02d",
				tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
				tmv.tm_hour, tmv.tm_min, tmv.tm_sec);
		logFileLine(std::string("date:     ") + when);
		logFileLine("device:   " + (deviceName.empty()
				? std::string("(backend default)") : deviceName));
		logFileLine(std::string("backend:  ") + backendName(backend));
		logFileLine("chunk:    " + std::to_string(chunkMB) + " MB");
		logFileLine("repeats:  " + std::to_string(BENCH_REPEATS));
		logFileLine(std::string("mode:     ")
				+ (stress ? "stress test, " : "")
				+ (parallel > 1
						? "simultaneous chunks ("
								+ std::to_string(parallel) + " workers)"
						: "sequential chunks"));
		logFileLine("================================================================");
	}

	BenchJob *job = new BenchJob;
	job->hwnd = g_main;
	job->platform = p;
	job->device = d;
	job->deviceName = deviceName;
	job->backend = backend;
	job->chunkMB = chunkMB;
	job->repeats = BENCH_REPEATS;
	job->parallel = parallel;
	// PTX era selection from the CUDA version selector
	job->ptxRung = (int) SendMessageA(g_cudaCombo, CB_GETITEMDATA,
			(WPARAM) SendMessageA(g_cudaCombo, CB_GETCURSEL, 0, 0), 0);
	// device index for the non-OpenCL backends: the platform dropdown
	// lists that backend's devices, so its selection is the device index;
	// -1 makes benchThread fall back to the device name mapping
	job->backendDevice = backend == BACKEND_OPENCL ? -1
			: (p >= 0 && p < (int) g_backendDevs[backend].size() ? p : -1);
	job->stress = stress;
	CreateThread(NULL, 0, benchThread, job, 0, NULL);
}

// ------------------------------------------------------------------ controls

static HFONT makeFont(const char *name, int points, bool bold,
		DWORD pitchAndFamily) {
	LOGFONTA lf;
	memset(&lf, 0, sizeof(lf));
	HDC screen = GetDC(NULL);
	lf.lfHeight = -MulDiv(points, GetDeviceCaps(screen, LOGPIXELSY), 72);
	lf.lfWeight = bold ? FW_BOLD : FW_NORMAL;
	lf.lfCharSet = DEFAULT_CHARSET;
	lf.lfClipPrecision = CLIP_DEFAULT_PRECIS;
	lf.lfQuality = PROOF_QUALITY;
	lf.lfPitchAndFamily = pitchAndFamily;
	strncpy(lf.lfFaceName, name, LF_FACESIZE - 1);
	lf.lfFaceName[LF_FACESIZE - 1] = '\0';
	HFONT font = CreateFontIndirectA(&lf);
	ReleaseDC(NULL, screen);
	return font;
}

static HWND makeControl(const char *cls, const char *text, DWORD style,
		int x, int y, int w, int h, HWND parent, int id, HFONT font) {
	HWND c = CreateWindowExA(0, cls, text,
			WS_CHILD | WS_VISIBLE | style, x, y, w, h, parent, (HMENU) (INT_PTR) id,
			(HINSTANCE) GetWindowLongPtrA(g_main, GWLP_HINSTANCE), NULL);
	if (font)
		SendMessageA(c, WM_SETFONT, (WPARAM) font, TRUE);
	return c;
}

static void createControls(HWND hwnd) {
	g_main = hwnd;
	InitCommonControls();

	// fonts: proportional UI font and fixed pitch log font
	HFONT uiFont = makeFont("Segoe UI", 9, false, VARIABLE_PITCH | FF_SWISS);
	g_logFont = makeFont("Consolas", 10, false, FIXED_PITCH | FF_MODERN);

	// --- row 1: device dropdown (the selected device sits on top)
	makeControl("STATIC", "Device:", SS_LEFT, 12, 14, 58, 16, hwnd, 0,
			uiFont);
	g_deviceCombo = makeControl("COMBOBOX", "",
			CBS_DROPDOWNLIST | WS_VSCROLL, 72, 10, 300, 300, hwnd,
			ID_DEVICE_COMBO, uiFont);

	// --- row 2: platform dropdown, directly under the device
	makeControl("STATIC", "Platform:", SS_LEFT, 12, 42, 58, 16, hwnd, 0,
			uiFont);
	g_platformCombo = makeControl("COMBOBOX", "",
			CBS_DROPDOWNLIST | WS_VSCROLL, 72, 38, 300, 300, hwnd,
			ID_PLATFORM_COMBO, uiFont);

	// --- row 3: backend toggle group + conditional selectors + run buttons
	makeControl("BUTTON", "Test backend", BS_GROUPBOX, 12, 66, 252, 44, hwnd,
			0, uiFont);
	g_radioOpencl = makeControl("BUTTON", "OpenCL",
			BS_AUTORADIOBUTTON | WS_GROUP, 22, 82, 60, 18, hwnd, ID_RADIO_OPENCL,
			uiFont);
	g_radioCuda = makeControl("BUTTON", "CUDA", BS_AUTORADIOBUTTON, 84, 82,
			50, 18, hwnd, ID_RADIO_CUDA, uiFont);
	g_radioRocm = makeControl("BUTTON", "ROCm", BS_AUTORADIOBUTTON, 136, 82,
			54, 18, hwnd, ID_RADIO_ROCM, uiFont);
	g_radioVulkan = makeControl("BUTTON", "Vulkan", BS_AUTORADIOBUTTON, 192,
			82, 62, 18, hwnd, ID_RADIO_VULKAN, uiFont);
	SendMessageA(g_radioOpencl, BM_SETCHECK, BST_CHECKED, 0);

	// CUDA version selector (PTX era), only visible for the CUDA backend
	g_cudaLabel = makeControl("STATIC", "PTX:", SS_LEFT, 276, 74, 30, 16,
			hwnd, 0, uiFont);
	g_cudaCombo = makeControl("COMBOBOX", "", CBS_DROPDOWNLIST, 308, 70, 206,
			300, hwnd, ID_CUDA_COMBO, uiFont);
	{
		struct { const char *label; int rung; } ptxChoices[] = {
			{ "Auto (full ladder)", CUDA_PTX_AUTO },
			{ "CUDA 10.1+ (PTX ISA 6.4)", CUDA_PTX_101 },
			{ "CUDA 6.0-10.0 (PTX ISA 4.0)", CUDA_PTX_60 },
			{ "CUDA 5.0-5.5 (PTX ISA 3.1)", CUDA_PTX_50 },
		};
		for (size_t i = 0; i < sizeof(ptxChoices) / sizeof(ptxChoices[0]);
				i++) {
			int idx = (int) SendMessageA(g_cudaCombo, CB_ADDSTRING, 0,
					(LPARAM) ptxChoices[i].label);
			SendMessageA(g_cudaCombo, CB_SETITEMDATA, idx, ptxChoices[i].rung);
			if (ptxChoices[i].rung == CUDA_PTX_AUTO)
				SendMessageA(g_cudaCombo, CB_SETCURSEL, idx, 0);
		}
	}
	ShowWindow(g_cudaLabel, SW_HIDE);
	ShowWindow(g_cudaCombo, SW_HIDE);

	/** the ROCm agent selector is gone: the platform dropdown lists the
	 * selected backend's devices (ROCm agents included) with the running
	 * backend's version, so one selector covers every backend */
	g_runButton = makeControl("BUTTON", "Run Test", BS_DEFPUSHBUTTON, 526,
			66, 100, 28, hwnd, ID_RUN_BUTTON, uiFont);
	g_stressButton = makeControl("BUTTON", "Stress Test", BS_PUSHBUTTON, 630,
			66, 116, 28, hwnd, ID_STRESS_BUTTON, uiFont);
	EnableWindow(g_runButton, FALSE); // until platforms are enumerated
	EnableWindow(g_stressButton, FALSE); // until the backend probe is done

	// --- row 4: chunk size + simultaneous chunks
	makeControl("STATIC", "Chunk size:", SS_LEFT, 12, 118, 70, 16, hwnd, 0,
			uiFont);
	g_chunkCombo = makeControl("COMBOBOX", "", CBS_DROPDOWNLIST, 84, 114, 92,
			300, hwnd, ID_CHUNK_COMBO, uiFont);
	g_simulCheck = makeControl("BUTTON", "Simultaneous chunks",
			BS_AUTOCHECKBOX, 188, 116, 148, 20, hwnd, ID_SIMUL_CHECK, uiFont);
	SendMessageA(g_simulCheck, BM_SETCHECK, BST_UNCHECKED, 0);
	/** WS_VSCROLL: the list reaches all system cores and can outgrow the
	 * dropdown's visible rows, so it has to scroll */
	g_simulCores = makeControl("COMBOBOX", "", CBS_DROPDOWNLIST | WS_VSCROLL,
			338, 114, 50, 300, hwnd, ID_SIMUL_CORES, uiFont);
	{
		/** the dropdown starts at 2 chunks (simultaneous needs more than
		 * one to do anything) and reaches all system cores; single core
		 * machines keep the lone "1" entry */
		unsigned n = std::thread::hardware_concurrency();
		if (n == 0)
			n = 1;
		if (n > 64)
			n = 64; /** a dropdown beyond that is not usable */
		unsigned first = n >= 2 ? 2 : 1;
		for (unsigned i = first; i <= n; i++) {
			int idx = (int) SendMessageA(g_simulCores, CB_ADDSTRING, 0,
					(LPARAM) std::to_string(i).c_str());
			SendMessageA(g_simulCores, CB_SETITEMDATA, idx, (int) i);
			if (i == (n < 4 ? n : 4))
				SendMessageA(g_simulCores, CB_SETCURSEL, idx, 0);
		}
	}
	EnableWindow(g_simulCores, FALSE); /** until the checkbox is checked */
	makeControl("STATIC", "cores", SS_LEFT, 392, 118, 34, 16, hwnd, 0, uiFont);
	/** the log toggle button is positioned by layoutBottom() between the
	 * chunk grid and the log window (over the log console) */
	g_logButton = makeControl("BUTTON", "Log  \x96  hide", BS_PUSHBUTTON,
			664, 80, 92, 26, hwnd, ID_LOG_BUTTON, uiFont);

	// --- warning row between the controls and the grid, only shown while
	// more than 4 simultaneous chunks are selected; red owner-drawn,
	// plain statics cannot carry a colour
	g_warnFont = makeFont("Segoe UI", 9, true, VARIABLE_PITCH | FF_SWISS);
	g_simulWarning = makeControl("STATIC",
			"[WARNING: more than 4 simultaneous chunks may cause stability "
			"issues, or even crash your system]",
			SS_OWNERDRAW | SS_NOPREFIX, 12, 146, 740, 16, hwnd,
			ID_SIMUL_WARN, g_warnFont);
	ShowWindow(g_simulWarning, SW_HIDE);

	/** the log window starts visible: the user watches the run stream
	 * into it from the first line on */
	g_logEdit = makeControl(g_richClass ? g_richClass : "EDIT", "",
			ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL | WS_HSCROLL,
			12, 366, 520, 160, hwnd, ID_LOG_EDIT, g_logFont);
	ShowWindow(g_logEdit, SW_SHOWNORMAL);

	// --- "log to file" checkbox, bottom row above the status bar,
	// positioned by layoutBottom(); unchecked = no log files at all
	g_logFileCheck = makeControl("BUTTON", "Log to file", BS_AUTOCHECKBOX,
			12, WINDOW_H - 60, 160, 20, hwnd, ID_LOGFILE_CHECK, uiFont);
	SendMessageA(g_logFileCheck, BM_SETCHECK, BST_UNCHECKED, 0);

	// --- status bar
	g_status = makeControl(STATUSCLASSNAME, "",
			SBARS_SIZEGRIP | SBARS_TOOLTIPS, 0, WINDOW_H - 60, WINDOW_W, 24,
			hwnd, ID_STATUS, uiFont);

	// --- chunk grid resources
	g_uiFont = uiFont;
	g_chunkBrushes[CS_IDLE] = CreateSolidBrush(COLOR_CHUNK_IDLE);
	g_chunkBrushes[CS_RUNNING] = CreateSolidBrush(COLOR_CHUNK_RUNNING);
	g_chunkBrushes[CS_OK] = CreateSolidBrush(COLOR_CHUNK_OK);
	g_chunkBrushes[CS_FAILED] = CreateSolidBrush(COLOR_CHUNK_FAILED);
	g_chunkPen = CreatePen(PS_SOLID, 1, RGB(70, 70, 70));

	layoutTop(hwnd);
	layoutBottom(hwnd);
	rebuildGrid();
}

// ------------------------------------------------------------------ wndproc

static LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wParam,
		LPARAM lParam) {
	switch (msg) {
	case WM_CREATE:
		createControls(hwnd);
		// enumerate OpenCL platforms in the background
		CreateThread(NULL, 0, enumThread, NULL, 0, NULL);
		return 0;

	case WM_SIZE: {
		RECT rc;
		GetClientRect(hwnd, &rc);
		// keep the status bar glued to the bottom edge
		if (g_status) {
			int h = 24;
			MoveWindow(g_status, 0, rc.bottom - h, rc.right, h, TRUE);
		}
		// the device/platform dropdowns stretch and the run/stress
		// buttons follow the right edge with the client width
		layoutTop(hwnd);
		// the chunk grid, the log and the "log to file" row stretch with
		// the client area, the block map scales along with them
		layoutBottom(hwnd);
		return 0;
	}

	case WM_DRAWITEM: {
		/** the red simultaneous chunks warning owns its painting */
		DRAWITEMSTRUCT *dis = (DRAWITEMSTRUCT *) lParam;
		if (dis->CtlID == ID_SIMUL_WARN) {
			HDC dc = dis->hDC;
			HGDIOBJ oldFont = NULL;
			COLORREF oldColor;
			SetBkMode(dc, TRANSPARENT);
			if (g_warnFont)
				oldFont = SelectObject(dc, g_warnFont);
			oldColor = SetTextColor(dc, RGB(220, 0, 0));
			DrawTextA(dc, "[WARNING: more than 4 simultaneous chunks may "
					"cause stability issues, or even crash your system]",
					-1, &dis->rcItem,
					DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
			SetTextColor(dc, oldColor);
			if (oldFont)
				SelectObject(dc, oldFont);
			return TRUE;
		}
		break;
	}

	case WM_GETMINMAXINFO: {
		/** keep the client area big enough for grid + log + status bar */
		MINMAXINFO *mmi = (MINMAXINFO *) lParam;
		RECT wr = { 0, 0, CLIENT_MIN_W, CLIENT_MIN_H };
		AdjustWindowRectEx(&wr, GetWindowLongA(hwnd, GWL_STYLE), FALSE,
				GetWindowLongA(hwnd, GWL_EXSTYLE));
		mmi->ptMinTrackSize.x = wr.right - wr.left;
		mmi->ptMinTrackSize.y = wr.bottom - wr.top;
		return 0;
	}

	case WM_COMMAND: {
		int id = LOWORD(wParam);
		int code = HIWORD(wParam);
		if (id == ID_RUN_BUTTON && code == BN_CLICKED) {
			if (g_running) {
				// the button shows "Stop" while a test runs: request the
				// stop, the backend halts after the current chunk
				if (!g_stopRequested.load()) {
					g_stopRequested = true;
					appendLog("Stop requested, finishing the current chunk...");
					setStatus("Stopping after the current chunk...");
				}
			} else {
				startBenchmark(false);
			}
			return 0;
		}
		if (id == ID_STRESS_BUTTON && code == BN_CLICKED) {
			if (g_running) {
				if (!g_stopRequested.load()) {
					g_stopRequested = true;
					appendLog("Stop requested, finishing the current chunk...");
					setStatus("Stopping after the current chunk...");
				}
			} else {
				startBenchmark(true);
			}
			return 0;
		}
		if (id == ID_LOG_BUTTON && code == BN_CLICKED) {
			setLogVisible(!g_logVisible);
			return 0;
		}
		if (id == ID_SIMUL_CHECK && code == BN_CLICKED) {
			// the core count dropdown is only usable while the checkbox
			// is checked
			bool on = SendMessageA(g_simulCheck, BM_GETCHECK, 0, 0)
					== BST_CHECKED;
			EnableWindow(g_simulCores, on);
			updateSimulWarning();
			return 0;
		}
		if (id == ID_SIMUL_CORES && code == CBN_SELCHANGE) {
			updateSimulWarning();
			return 0;
		}
		if (id == ID_RADIO_OPENCL || id == ID_RADIO_CUDA
				|| id == ID_RADIO_ROCM || id == ID_RADIO_VULKAN) {
			// the backend specific selectors appear and disappear with the
			// selection, the platform dropdown is rebuilt for the new
			// backend's device list, and the chunk map is sized from the
			// selected device's memory (rebuildPlatformCombo does that)
			updateBackendSelectors();
			return 0;
		}
		if (id == ID_PLATFORM_COMBO && code == CBN_SELCHANGE) {
			// OpenCL: the platform decides which devices the device
			// dropdown offers; the other backends list their devices here
			if (selectedBackend() == BACKEND_OPENCL)
				fillDeviceCombo((int) SendMessageA(g_platformCombo,
						CB_GETCURSEL, 0, 0));
			if (!g_running)
				rebuildGrid();
			return 0;
		}
		if ((id == ID_DEVICE_COMBO || id == ID_CHUNK_COMBO)
				&& code == CBN_SELCHANGE) {
			if (!g_running)
				rebuildGrid();
			return 0;
		}
		return 0;
	}

	case WM_APP_PLATFORMS: {
		std::unique_ptr<std::vector<PlatformEntry> > box(
				(std::vector<PlatformEntry> *) lParam);
		g_platforms = std::move(*box);
		rebuildPlatformCombo();
		return 0;
	}

	case WM_APP_LOG: {
		std::unique_ptr<std::string> line((std::string *) lParam);
		stripAnsi(*line);
		appendLogGui(*line);
		return 0;
	}

	case WM_APP_DONE: {
		g_running = false;
		SetWindowTextA(g_runButton, "Run Test");
		EnableWindow(g_runButton, TRUE);
		EnableWindow(g_stressButton,
				(g_backendFlags & 7) != 0 || !g_platforms.empty());
		/** when the log window is hidden the test pops it up with the
		 * result, and the bottom status bar says finished or failed */
		if (!g_logVisible)
			setLogVisible(true);
		if (wParam == 0) {
			// bold green success line, plain mirror into the log file
			appendLogStyled("Test has completed successfully without issues",
					true, RGB(0, 160, 0));
			logFileLine("Test has completed successfully without issues");
			setStatus("Test completed successfully");
		} else if (wParam == 1) {
			// bold red failure line as soon as any chunk failed
			appendLogStyled("Test has completed with ERRORS", true,
					RGB(215, 0, 0));
			logFileLine("Test has completed with ERRORS");
			setStatus("Test completed with ERRORS");
		} else {
			appendLog("Test stopped by user");
			setStatus("Test stopped by user");
		}
		return 0;
	}

	case WM_APP_BACKENDNOTE: {
		std::unique_ptr<std::string> note((std::string *) lParam);
		appendLog(*note);
		return 0;
	}

	case WM_APP_BACKENDS: {
		// enable only the backends that are actually present on this machine
		EnableWindow(g_radioCuda, (wParam & 1) != 0);
		EnableWindow(g_radioRocm, (wParam & 2) != 0);
		EnableWindow(g_radioVulkan, (wParam & 4) != 0);
		g_backendFlags = (unsigned) wParam;
		/** the probe thread enumerated the device lists and versions off
		 * the UI thread; take ownership of the result and cache it: the
		 * platform dropdown shows the list of the selected backend, with
		 * the CUDA driver / ROCm runtime version in every entry */
		std::unique_ptr<BackendProbeResult> probe(
				(BackendProbeResult *) lParam);
		if (wParam & 1) {
			g_backendDevs[BACKEND_CUDA] = probe->cuda;
			g_cudaDriverVersion = probe->cudaDriverVersion;
		}
		if (wParam & 2) {
			g_backendDevs[BACKEND_ROCM] = probe->rocm;
			g_rocmVersion = probe->rocmVersion;
		}
		if (wParam & 4)
			g_backendDevs[BACKEND_VULKAN] = probe->vulkan;
		/** rebuild the platform dropdown for the selected backend (its
		 * device list may have just arrived) */
		updateBackendSelectors();
		// Run stays possible when a non-OpenCL backend is present even if
		// this machine has no OpenCL platform at all; the stress test runs
		// on every backend, so it shares the condition
		EnableWindow(g_runButton, (wParam & 7) != 0 || !g_platforms.empty());
		EnableWindow(g_stressButton,
				(wParam & 7) != 0 || !g_platforms.empty());
		return 0;
	}

	case WM_APP_CHUNKSTART: {
		std::unique_ptr<ChunkResult> result((ChunkResult *) lParam);
		size_t i = (size_t) wParam;
		if (i < g_chunkStates.size()) {
			g_chunkStates[i] = CS_RUNNING;
			g_chunkResults[i] = *result;
			redrawGrid();
		}
		return 0;
	}

	case WM_APP_CHUNKDONE: {
		std::unique_ptr<ChunkResult> result((ChunkResult *) lParam);
		size_t i = (size_t) wParam;
		if (i < g_chunkStates.size()) {
			g_chunkStates[i] = result->ok ? CS_OK : CS_FAILED;
			g_chunkResults[i] = *result;
			redrawGrid();
		}
		return 0;
	}

	case WM_PAINT: {
		// double buffered painting of the chunk grid, clipped to the grid area
		PAINTSTRUCT ps;
		HDC hdc = BeginPaint(hwnd, &ps);
		/** erase the update region first: after a resize or a log
		 * toggle the grid moves or shrinks, and the block pixels that
		 * stay where the grid used to be would read as sectors in the
		 * wrong place; the update region carries them away
		 * (WS_CLIPCHILDREN keeps the erase off the child controls) */
		FillRect(hdc, &ps.rcPaint, GetSysColorBrush(COLOR_BTNFACE));
		if (g_gridRect.right > g_gridRect.left
				&& g_gridRect.bottom > g_gridRect.top) {
			HRGN clip = CreateRectRgnIndirect(&g_gridRect);
			SelectClipRgn(hdc, clip);
			DeleteObject(clip);

			int w = g_gridRect.right - g_gridRect.left;
			int h = g_gridRect.bottom - g_gridRect.top;
			HDC mem = CreateCompatibleDC(hdc);
			HBITMAP bmp = CreateCompatibleBitmap(hdc, w, h);
			HBITMAP oldBmp = (HBITMAP) SelectObject(mem, bmp);
			RECT local = { 0, 0, w, h };
			FillRect(mem, &local, GetSysColorBrush(COLOR_BTNFACE));
			drawGrid(mem);
			BitBlt(hdc, g_gridRect.left, g_gridRect.top, w, h, mem, 0, 0,
					SRCCOPY);
			SelectObject(mem, oldBmp);
			DeleteDC(mem);
			DeleteObject(bmp);
		}
		EndPaint(hwnd, &ps);
		return 0;
	}

	case WM_LBUTTONDOWN: {
		hideChunkPopup();
		if (g_layout.cols <= 0 || g_chunkStates.empty())
			return 0;
		int x = GET_X_LPARAM(lParam);
		int y = GET_Y_LPARAM(lParam);
		if (x < g_gridRect.left || y < g_gridRect.top
				|| x >= g_gridRect.right || y >= g_gridRect.bottom)
			return 0;
		int step = g_layout.cell + g_layout.gap;
		const int offY = gridOffsetY();
		int col = (x - g_gridRect.left) / step;
		int row = (y - g_gridRect.top - offY) / step;
		if (row < 0)
			return 0; // above the centred block map
		size_t idx = (size_t) row * (size_t) g_layout.cols + (size_t) col;
		if (idx >= g_chunkStates.size() || g_chunkStates[idx] == CS_IDLE)
			return 0; // nothing verified for this chunk yet
		/** the uneven final block is drawn narrower: clicks beside the
		 * sliver land in the gap, not in the block */
		int cellW = g_layout.cell;
		if (g_partialMB > 0 && idx + 1 == g_chunkStates.size()) {
			unsigned long long chunkMB =
					(unsigned long long) currentChunkMB();
			if (chunkMB > 0) {
				cellW = (int) ((unsigned long long) g_layout.cell
						* g_partialMB / chunkMB);
				if (cellW < 2)
					cellW = 2;
			}
		}
		// click must land inside a block, not in the gap
		if (x - g_gridRect.left - col * step > cellW
				|| y - g_gridRect.top - offY - row * step > g_layout.cell)
			return 0;
		showChunkPopup(x, y, g_chunkResults[idx]);
		return 0;
	}

	case WM_CLOSE:
		DestroyWindow(hwnd);
		return 0;

	case WM_DESTROY:
		PostQuitMessage(0);
		return 0;

	default:
		return DefWindowProcA(hwnd, msg, wParam, lParam);
	}
}

// ------------------------------------------------------------------- WinMain

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance,
		LPSTR lpCmdLine, int nCmdShow) {
	(void) hPrevInstance;
	(void) lpCmdLine;

	INITCOMMONCONTROLSEX icc;
	icc.dwSize = sizeof(icc);
	icc.dwICC = ICC_STANDARD_CLASSES | ICC_BAR_CLASSES;
	InitCommonControlsEx(&icc);

	/** load a rich edit control for the log window before the main window
	 * (and its controls) is created */
	initRichEdit();

	WNDCLASSA wc;
	memset(&wc, 0, sizeof(wc));
	wc.lpfnWndProc = wndProc;
wc.hInstance = hInstance;
	wc.hIcon = LoadIcon(NULL, IDI_APPLICATION);
	wc.hCursor = LoadCursor(NULL, IDC_ARROW);
	wc.hbrBackground = (HBRUSH) (COLOR_BTNFACE + 1);
wc.lpszClassName = "poclmembenchGui";
	RegisterClassA(&wc);

	/** WS_CLIPCHILDREN: the chunk grid is painted by the main window into
	 * the gaps between the child controls; without it a repaint could
	 * draw over the dropdowns, the buttons and the log window */
	HWND hwnd = CreateWindowExA(0, wc.lpszClassName, APP_TITLE,
			WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT,
			CW_USEDEFAULT, WINDOW_W, WINDOW_H, NULL, NULL, hInstance, NULL);
	if (!hwnd)
		return 1;

	ShowWindow(hwnd, nCmdShow);
	UpdateWindow(hwnd);

	MSG msg;
	while (GetMessageA(&msg, NULL, 0, 0) > 0) {
		TranslateMessage(&msg);
		DispatchMessageA(&msg);
	}
	return (int) msg.wParam;
}