// ---------------------------------------------------------------------------
// poclmembench 2.0 WinGUI - native Windows GUI frontend (proof of concept)
//
// Win32 application without external UI dependencies. It reuses the OclEngine
// benchmark core: the engine output is captured through a std::streambuf and
// forwarded to the log window, the chunk observer callback will drive the
// VRAM chunk grid.
// ---------------------------------------------------------------------------
#include <windows.h>
#include <windowsx.h>
#include <commctrl.h>
#include <atomic>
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
#include "CudaBackend.hpp"
#include "RocmBackend.hpp"
#include "VulkanBackend.hpp"

// ---------------------------------------------------------------- constants
static const char *APP_TITLE = "poclmembench 2.0 - WinGUI";
static const int WINDOW_W = 780;
static const int WINDOW_H = 580;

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
#define ID_LAZY_CHECK    112
#define ID_LAZY_WARN    113

// custom window messages
#define WM_APP_PLATFORMS (WM_APP + 1) /** enumeratePlatforms() finished */
#define WM_APP_LOG       (WM_APP + 2) /** one log line, LPARAM = new std::string* */
#define WM_APP_DONE      (WM_APP + 3) /** benchmark finished, wParam = result */
#define WM_APP_CHUNKSTART (WM_APP + 4) /** chunk started, wParam = chunk index, LPARAM = new ChunkResult* */
#define WM_APP_CHUNKDONE  (WM_APP + 5) /** chunk verified, wParam = index, LPARAM = new ChunkResult* */
#define WM_APP_BACKENDS   (WM_APP + 6) /** backend probe done, wParam bit0 = CUDA, bit1 = ROCm, bit2 = Vulkan available */
#define WM_APP_BACKENDNOTE (WM_APP + 7) /** backend probe note, LPARAM = new std::string* */

// VRAM chunk grid geometry (client coordinates)
#define GRID_X    12
#define GRID_Y    96
#define GRID_W    740
#define GRID_H    250
#define LEGEND_H  22

// console log window: top edge fixed below the grid, anchored to the bottom
// edge above the status bar so it stretches with the client area
#define LOG_TOP_Y   366
#define LOG_MIN_H   60
/** smallest client area the layout supports (grid + log + status bar) */
#define CLIENT_MIN_W 764
#define CLIENT_MIN_H 484

// chunk block colors, defrag style
#define COLOR_CHUNK_IDLE    RGB(130, 130, 130) /** disabled gray before the test */
#define COLOR_CHUNK_RUNNING RGB(120, 190, 255) /** light blue while benchmarking */
#define COLOR_CHUNK_OK      RGB( 60, 175,  75) /** green when verified OK */
#define COLOR_CHUNK_FAILED  RGB(215,  60,  50) /** red on crc/error/artifact failure */

/** chunk size choices offered in the dropdown, in MB */
static const int CHUNK_SIZES[] = { 16, 32, 64, 128, 256, 512 };
static const int CHUNK_SIZE_DEFAULT = 128;
static const int BENCH_REPEATS = 100;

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
static HWND g_logButton = NULL;
static HWND g_lazyCheck = NULL;
static HWND g_lazyWarning = NULL;
static HFONT g_warnFont = NULL;
static HWND g_logEdit = NULL;
static HWND g_status = NULL;
static HFONT g_logFont = NULL;

static std::vector<PlatformEntry> g_platforms; /** cached enumeration result */
static bool g_running = false;
/** set by the Stop button; the bench thread sees it through the chunk
 * observer, which then returns false to stop the backend */
static std::atomic<bool> g_stopRequested(false);
static bool g_logVisible = false;

/** display state of one VRAM chunk block */
enum ChunkState { CS_IDLE = 0, CS_RUNNING = 1, CS_OK = 2, CS_FAILED = 3 };

/** WM_APP_BACKENDS probe result: bit0 CUDA, bit1 ROCm, bit2 Vulkan present */
static unsigned g_backendFlags = 0;

static std::vector<ChunkState> g_chunkStates;
static std::vector<ChunkResult> g_chunkResults;

/** block layout of the chunk grid, computed from the chunk count */
struct GridLayout {
	int cell; /** block edge length in pixels */
	int gap;  /** space between blocks in pixels */
	int cols; /** blocks per row */
	int rows; /** number of rows */
};
static GridLayout g_layout = { 0, 0, 0, 0 };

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

/** puts one line into the log window only; the file mirror happens in
 * appendLog()/LogStreamBuf, never twice for the same line */
static void appendLogGui(const std::string &line) {
	if (!g_logEdit)
		return;
	// the edit control needs CRLF to start a new line for every chunk
	std::string text = line;
	text += "\r\n";
	int len = GetWindowTextLengthA(g_logEdit);
	SendMessageA(g_logEdit, EM_SETSEL, (WPARAM) len, (LPARAM) len);
	SendMessageA(g_logEdit, EM_REPLACESEL, FALSE, (LPARAM) text.c_str());
	SendMessageA(g_logEdit, EM_SCROLLCARET, 0, 0);
}

static void appendLog(const std::string &line) {
	appendLogGui(line);
	logFileLine(line);
}

static void setStatus(const char *text) {
	if (g_status)
		SendMessageA(g_status, SB_SETTEXTA, 0, (LPARAM) text);
}

/** the log window is anchored to the bottom and stretches with the client */
static void layoutLog(HWND hwnd) {
	if (!g_logEdit || !g_logVisible)
		return;
	RECT rc;
	GetClientRect(hwnd, &rc);
	const int statusH = 24;
	/** the lazy chunking checkbox row above the status bar */
	int h = rc.bottom - LOG_TOP_Y - statusH - 30;
	if (h < LOG_MIN_H)
		h = LOG_MIN_H;
	int w = rc.right - 24;
	if (w < 100)
		w = 100;
	MoveWindow(g_logEdit, 12, LOG_TOP_Y, w, h, TRUE);
}

static void setLogVisible(bool visible) {
	g_logVisible = visible;
	ShowWindow(g_logEdit, visible ? SW_SHOWNORMAL : SW_HIDE);
	SetWindowTextA(g_logButton, visible ? "Log  \x96  hide" : "Log  \x96  show");
	layoutLog(g_main);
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

// ------------------------------------------------------------- chunk grid

static void hideChunkPopup(); /** forward, defined in the popup section */

/** currently selected chunk size in MB from the dropdown */
static int currentChunkMB() {
	int sel = (int) SendMessageA(g_chunkCombo, CB_GETCURSEL, 0, 0);
	int mb = (int) SendMessageA(g_chunkCombo, CB_GETITEMDATA, (WPARAM) sel, 0);
	return mb > 0 ? mb : CHUNK_SIZE_DEFAULT;
}

/**
 * Pick a block size so that n blocks fit into the grid area, defrag style.
 * Bigger chunks -> fewer, bigger blocks; smaller chunks -> more, smaller ones.
 */
static void computeLayout(size_t n) {
	static const int cellSizes[] = { 18, 14, 10, 7, 5, 3, 2 };
	const size_t nSizes = sizeof(cellSizes) / sizeof(cellSizes[0]);
	g_layout.cell = 0;
	g_layout.gap = 0;
	g_layout.cols = 0;
	g_layout.rows = 0;
	if (n == 0)
		return;
	int availH = GRID_H - LEGEND_H;
	for (size_t i = 0; i < nSizes; i++) {
		int cell = cellSizes[i];
		int gap = (cell >= 10) ? 3 : 2;
		int cols = (GRID_W + gap) / (cell + gap);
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
	int cols = (GRID_W + gap) / (cell + gap);
	g_layout.cell = cell;
	g_layout.gap = gap;
	g_layout.cols = cols;
	g_layout.rows = (int) ((n + cols - 1) / cols);
}

/** schedule a repaint of the grid area */
static void redrawGrid() {
	if (!g_main)
		return;
	RECT rc = { GRID_X - 2, GRID_Y - 2, GRID_X + GRID_W + 2, GRID_Y + GRID_H + 2 };
	InvalidateRect(g_main, &rc, FALSE);
}

/** devices of one backend, empty when the backend is not present */
static std::vector<BackendDeviceInfo> backendDevices(BackendKind kind);

/**
 * (Re)build the chunk map for the selected device and chunk size:
 * all blocks start disabled (gray), results are cleared.
 */
static void rebuildGrid() {
	hideChunkPopup();
	size_t n = 0;
	int p = (int) SendMessageA(g_platformCombo, CB_GETCURSEL, 0, 0);
	int d = (int) SendMessageA(g_deviceCombo, CB_GETCURSEL, 0, 0);
	unsigned long long deviceMem = 0;
	if (p != CB_ERR && d != CB_ERR && p < (int) g_platforms.size()) {
		const PlatformEntry &pe = g_platforms[p];
		if (d < (int) pe.devices.size())
			deviceMem = pe.devices[d].globalMem;
	} else {
		// no OpenCL device selected: fall back to the first device of the
		// selected backend, CUDA/ROCm/Vulkan work without an OpenCL entry
		BackendKind backend = selectedBackend();
		if (backend != BACKEND_OPENCL) {
			std::vector<BackendDeviceInfo> list = backendDevices(backend);
			if (!list.empty())
				deviceMem = list[0].globalMem;
		}
	}
	if (deviceMem > 0) {
		unsigned long mSIZE =
				(unsigned long) currentChunkMB() * (1024ul * 1024ul);
		if (mSIZE > 1) {
			// same formula as OclEngine::AllocBuffers()
			n = (size_t) (deviceMem / (mSIZE - 1));
			if (n > 100000)
				n = 100000; // sanity cap
		}
	}
	g_chunkStates.assign(n, CS_IDLE);
	g_chunkResults.assign(n, ChunkResult());
	computeLayout(n);
	redrawGrid();
}

static void drawLegend(HDC hdc, int y) {
	static const char *labels[4] = { "waiting", "running", "OK", "FAILED" };
	int x = GRID_X;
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

/** paint all chunk blocks plus the legend into hdc (absolute grid coords) */
static void drawGrid(HDC hdc, int dx, int dy) {
	if (g_chunkStates.empty()) {
		HGDIOBJ oldFont = SelectObject(hdc, g_uiFont);
		SetBkMode(hdc, TRANSPARENT);
		SetTextColor(hdc, RGB(110, 110, 110));
		RECT tr = { GRID_X + dx, GRID_Y + dy, GRID_X + GRID_W + dx,
				GRID_Y + GRID_H + dy };
		DrawTextA(hdc, "No chunk map yet - pick a device and run a test", -1,
				&tr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
		SelectObject(hdc, oldFont);
		return;
	}
	HPEN pen = (g_layout.cell >= 5) ? g_chunkPen
			: (HPEN) GetStockObject(NULL_PEN);
	for (size_t i = 0; i < g_chunkStates.size(); i++) {
		int row = (int) (i / g_layout.cols);
		int col = (int) (i % g_layout.cols);
		int x = GRID_X + col * (g_layout.cell + g_layout.gap) + dx;
		int y = GRID_Y + row * (g_layout.cell + g_layout.gap) + dy;
		HGDIOBJ oldBrush = SelectObject(hdc, g_chunkBrushes[g_chunkStates[i]]);
		HGDIOBJ oldPen = SelectObject(hdc, pen);
		RoundRect(hdc, x, y, x + g_layout.cell, y + g_layout.cell, 3, 3);
		SelectObject(hdc, oldBrush);
		SelectObject(hdc, oldPen);
	}
	// legend under the blocks when there is room
	int legendY = GRID_Y + g_layout.rows * (g_layout.cell + g_layout.gap) + 4;
	if (legendY + 14 <= GRID_Y + GRID_H)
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
	/** 1 = lazy chunking (sequential), >1 = one worker per chunk */
	int parallel;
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
			if (job->backend == BACKEND_CUDA) {
				int idx = mapDeviceIndex(BACKEND_CUDA, job->deviceName);
				if (idx < 0)
					os << "FAILED (no CUDA device found)" << std::endl;
				else
					result = cudaBackend::run(idx, job->chunkMB, job->repeats,
							os, observer, job->parallel);
			} else if (job->backend == BACKEND_ROCM) {
				int idx = mapDeviceIndex(BACKEND_ROCM, job->deviceName);
				if (idx < 0)
					os << "FAILED (no ROCm device found)" << std::endl;
				else
					result = rocmBackend::run(idx, job->chunkMB, job->repeats,
							os, observer, 0, job->parallel);
			} else if (job->backend == BACKEND_VULKAN) {
				int idx = mapDeviceIndex(BACKEND_VULKAN, job->deviceName);
				if (idx < 0)
					os << "FAILED (no Vulkan device found)" << std::endl;
				else
					result = vulkanBackend::run(idx, job->chunkMB,
							job->repeats, os, observer, 0,
							job->parallel);
			} else {
				OclEngine engine(job->platform, job->device, os);
				engine.setChunkObserver(observer);
				os << "Selected device: " << engine.deviceName() << " ("
						<< engine.globalMemory() / (1024ull * 1024ull * 1024ull)
						<< " GB global memory)" << std::endl;
				engine.clinfo(os);
				result = engine.RunBench1("membench_write", job->chunkMB,
						job->repeats, job->parallel);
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

/** OpenCL enumeration + backend probing run off the UI thread */
static DWORD WINAPI enumThread(LPVOID param) {
	(void) param;
	std::vector<PlatformEntry> *box =
			new std::vector<PlatformEntry>(OclEngine::enumeratePlatforms());
	PostMessageA(g_main, WM_APP_PLATFORMS, 0, (LPARAM) box);
	// probe the non OpenCL backends (driver calls, keep them off the UI thread)
	int flags = 0;
	if (cudaBackend::available())
		flags |= 1;
	else {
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
	if (rocmBackend::available())
		flags |= 2;
	if (vulkanBackend::available())
		flags |= 4;
	PostMessageA(g_main, WM_APP_BACKENDS, flags, 0);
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

static void fillPlatformCombo() {
	SendMessageA(g_platformCombo, CB_RESETCONTENT, 0, 0);
	SendMessageA(g_deviceCombo, CB_RESETCONTENT, 0, 0);
	for (size_t i = 0; i < g_platforms.size(); i++) {
		const PlatformEntry &pe = g_platforms[i];
		std::string label = "[" + std::to_string(i) + "] " + pe.name + " ("
				+ pe.vendor + ")";
		SendMessageA(g_platformCombo, CB_ADDSTRING, 0, (LPARAM) label.c_str());
	}
	if (!g_platforms.empty()) {
		SendMessageA(g_platformCombo, CB_SETCURSEL, 0, 0);
		fillDeviceCombo(0);
		EnableWindow(g_runButton, TRUE);
		setStatus("Ready");
		rebuildGrid();
	} else {
		// no OpenCL platform: a present CUDA/ROCm/Vulkan backend can still
		// run the test, so keep Run enabled when the probe found one
		EnableWindow(g_runButton, (g_backendFlags & 7) != 0);
		setStatus("No OpenCL platforms found");
	}
}

// ----------------------------------------------------------------- run logic

static void startBenchmark() {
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

	// lazy chunking checked (default) = the standard sequential
	// behaviour, one chunk at a time; unchecked = parallel mode, one
	// worker per CPU core writing one chunk each
	bool lazy = SendMessageA(g_lazyCheck, BM_GETCHECK, 0, 0) == BST_CHECKED;
	int parallel = lazy ? 1 : (int) std::thread::hardware_concurrency();
	if (parallel < 1)
		parallel = 1;

	g_running = true;
	g_stopRequested = false;
	// the run button doubles as the Stop button while the test runs
	SetWindowTextA(g_runButton, "Stop");
	setLogVisible(true);
	setStatus("Running benchmark...");

	// OpenCL device name, used to map the selection onto CUDA/ROCm devices.
	// p/d are CB_ERR (-1) when nothing is selected, so both need a lower
	// bound check before indexing g_platforms with them.
	std::string deviceName;
	if (p >= 0 && d >= 0 && p < (int) g_platforms.size()
			&& d < (int) g_platforms[p].devices.size())
		deviceName = g_platforms[p].devices[d].name;

	appendLog("================================================================");
	appendLog("Run: platform " + std::to_string(p) + ", device "
			+ std::to_string(d) + ", backend " + backendName(backend)
			+ ", chunk " + std::to_string(chunkMB) + " MB, repeats "
			+ std::to_string(BENCH_REPEATS) + ", "
			+ (lazy ? "lazy chunking"
					: "parallel chunks (" + std::to_string(parallel)
						+ " workers)"));

	// reset the chunk map to "waiting" for the new run
	rebuildGrid();

	// console log mirror: one file per run in the folder the program
	// was started from, with device name and date in the header
	{
		std::lock_guard<std::mutex> lk(g_logFileMutex);
		if (g_logFile.is_open())
			g_logFile.close();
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
		logFileLine("mode:     " + (lazy ? "lazy chunking"
				: "parallel chunks (" + std::to_string(parallel)
					+ " workers)"));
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

	// --- row 1: platform + device dropdowns
	makeControl("STATIC", "Platform:", SS_LEFT, 12, 16, 60, 16, hwnd, 0,
			uiFont);
	g_platformCombo = makeControl("COMBOBOX", "",
			CBS_DROPDOWNLIST | WS_VSCROLL, 75, 12, 320, 300, hwnd,
			ID_PLATFORM_COMBO, uiFont);
	makeControl("STATIC", "Device:", SS_LEFT, 415, 16, 55, 16, hwnd, 0,
			uiFont);
	g_deviceCombo = makeControl("COMBOBOX", "",
			CBS_DROPDOWNLIST | WS_VSCROLL, 475, 12, 270, 300, hwnd,
			ID_DEVICE_COMBO, uiFont);

	// --- row 2: backend toggle group
	makeControl("BUTTON", "Test backend", BS_GROUPBOX, 12, 42, 262, 42, hwnd,
			0, uiFont);
	g_radioOpencl = makeControl("BUTTON", "OpenCL",
			BS_AUTORADIOBUTTON | WS_GROUP, 24, 60, 62, 18, hwnd, ID_RADIO_OPENCL,
			uiFont);
	g_radioCuda = makeControl("BUTTON", "CUDA", BS_AUTORADIOBUTTON, 88, 60,
			52, 18, hwnd, ID_RADIO_CUDA, uiFont);
	g_radioRocm = makeControl("BUTTON", "ROCm", BS_AUTORADIOBUTTON, 142, 60,
			56, 18, hwnd, ID_RADIO_ROCM, uiFont);
	g_radioVulkan = makeControl("BUTTON", "Vulkan", BS_AUTORADIOBUTTON, 200,
			60, 62, 18, hwnd, ID_RADIO_VULKAN, uiFont);
	SendMessageA(g_radioOpencl, BM_SETCHECK, BST_CHECKED, 0);

	// --- row 2: chunk size + run + log toggle
	makeControl("STATIC", "Chunk size:", SS_LEFT, 282, 60, 70, 16, hwnd, 0,
			uiFont);
	g_chunkCombo = makeControl("COMBOBOX", "", CBS_DROPDOWNLIST, 356, 56, 96,
			300, hwnd, ID_CHUNK_COMBO, uiFont);
	for (size_t i = 0; i < sizeof(CHUNK_SIZES) / sizeof(CHUNK_SIZES[0]); i++) {
		std::string label = std::to_string(CHUNK_SIZES[i]) + " MB";
		int idx = (int) SendMessageA(g_chunkCombo, CB_ADDSTRING, 0,
				(LPARAM) label.c_str());
		SendMessageA(g_chunkCombo, CB_SETITEMDATA, idx, CHUNK_SIZES[i]);
		if (CHUNK_SIZES[i] == CHUNK_SIZE_DEFAULT)
			SendMessageA(g_chunkCombo, CB_SETCURSEL, idx, 0);
	}
	g_runButton = makeControl("BUTTON", "Run test", BS_DEFPUSHBUTTON, 475, 54,
			120, 28, hwnd, ID_RUN_BUTTON, uiFont);
	g_logButton = makeControl("BUTTON", "Log  \x96  show", BS_PUSHBUTTON, 600,
			54, 155, 28, hwnd, ID_LOG_BUTTON, uiFont);
	EnableWindow(g_runButton, FALSE); // until platforms are enumerated

	// --- lazy chunking checkbox, bottom row above the status bar
	g_lazyCheck = makeControl("BUTTON",
			"Lazy chunking (standard: one chunk at a time)",
			BS_AUTOCHECKBOX, 12, 500, 360, 20, hwnd, ID_LAZY_CHECK, uiFont);
	SendMessageA(g_lazyCheck, BM_SETCHECK, BST_CHECKED, 0);
	/** red owner-drawn warning at the end of the row - plain statics
	 * cannot carry a colour, so it paints itself in WM_DRAWITEM */
	g_warnFont = makeFont("Segoe UI", 9, true, VARIABLE_PITCH | FF_SWISS);
	g_lazyWarning = makeControl("STATIC",
			"[EXPERIMENTAL: UNCHECKING CAN CRASH YOUR SYSTEM]",
			SS_OWNERDRAW | SS_NOPREFIX, 380, 500, 380, 20, hwnd,
			ID_LAZY_WARN, g_warnFont);

	// --- log window (hidden until toggled)
	g_logEdit = makeControl("EDIT", "",
			ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL | WS_HSCROLL,
			12, 366, 740, 160, hwnd, ID_LOG_EDIT, g_logFont);
	ShowWindow(g_logEdit, SW_HIDE); /** g_logVisible starts as false */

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
		// the lazy chunking checkbox sits in the bottom row above the
		// status bar
		if (g_lazyCheck)
			MoveWindow(g_lazyCheck, 12, rc.bottom - 24 - 26, 360, 20, TRUE);
		// the warning sits right-aligned at the end of the same row
		if (g_lazyWarning)
			MoveWindow(g_lazyWarning, rc.right - 380 - 12,
					rc.bottom - 24 - 26, 380, 20, TRUE);
		// the console log stretches with the client area
		layoutLog(hwnd);
		return 0;
	}

	case WM_DRAWITEM: {
		/** the red experimental warning next to the lazy chunking
		 * checkbox owns its painting */
		DRAWITEMSTRUCT *dis = (DRAWITEMSTRUCT *) lParam;
		if (dis->CtlID == ID_LAZY_WARN) {
			HDC dc = dis->hDC;
			HGDIOBJ oldFont = NULL;
			COLORREF oldColor;
			SetBkMode(dc, TRANSPARENT);
			if (g_warnFont)
				oldFont = SelectObject(dc, g_warnFont);
			oldColor = SetTextColor(dc, RGB(220, 0, 0));
			DrawTextA(dc, "[EXPERIMENTAL: UNCHECKING CAN CRASH YOUR "
					"SYSTEM]", -1, &dis->rcItem,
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
				startBenchmark();
			}
			return 0;
		}
		if (id == ID_LOG_BUTTON && code == BN_CLICKED) {
			setLogVisible(!g_logVisible);
			return 0;
		}
		if (id == ID_RADIO_OPENCL || id == ID_RADIO_CUDA
				|| id == ID_RADIO_ROCM || id == ID_RADIO_VULKAN) {
			// the chunk map is sized from the selected backend's device
			// memory, so it has to be rebuilt when the backend changes
			if (!g_running)
				rebuildGrid();
			return 0;
		}
		if (id == ID_PLATFORM_COMBO && code == CBN_SELCHANGE) {
			fillDeviceCombo((int) SendMessageA(g_platformCombo, CB_GETCURSEL, 0,
					0));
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
		fillPlatformCombo();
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
		SetWindowTextA(g_runButton, "Run test");
		EnableWindow(g_runButton, TRUE);
		setStatus(wParam == 0 ? "RESULT: OK"
				: wParam == 2 ? "RESULT: stopped" : "RESULT: FAILED");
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
		// Run stays possible when a non-OpenCL backend is present even if
		// this machine has no OpenCL platform at all
		EnableWindow(g_runButton, (wParam & 7) != 0 || !g_platforms.empty());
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
		RECT gridRc = { GRID_X - 2, GRID_Y - 2, GRID_X + GRID_W + 2,
				GRID_Y + GRID_H + 2 };
		HRGN clip = CreateRectRgnIndirect(&gridRc);
		SelectClipRgn(hdc, clip);
		DeleteObject(clip);

		HDC mem = CreateCompatibleDC(hdc);
		HBITMAP bmp = CreateCompatibleBitmap(hdc, GRID_W + 4, GRID_H + 4);
		HBITMAP oldBmp = (HBITMAP) SelectObject(mem, bmp);
		RECT local = { 0, 0, GRID_W + 4, GRID_H + 4 };
		FillRect(mem, &local, GetSysColorBrush(COLOR_BTNFACE));
		drawGrid(mem, -(GRID_X - 2), -(GRID_Y - 2));
		BitBlt(hdc, GRID_X - 2, GRID_Y - 2, GRID_W + 4, GRID_H + 4, mem, 0, 0,
				SRCCOPY);
		SelectObject(mem, oldBmp);
		DeleteDC(mem);
		DeleteObject(bmp);
		EndPaint(hwnd, &ps);
		return 0;
	}

	case WM_LBUTTONDOWN: {
		hideChunkPopup();
		if (g_layout.cols <= 0 || g_chunkStates.empty())
			return 0;
		int x = GET_X_LPARAM(lParam);
		int y = GET_Y_LPARAM(lParam);
		int step = g_layout.cell + g_layout.gap;
		if (x < GRID_X || y < GRID_Y)
			return 0;
		int col = (x - GRID_X) / step;
		int row = (y - GRID_Y) / step;
		// click must land inside a block, not in the gap
		if (x - GRID_X - col * step > g_layout.cell
				|| y - GRID_Y - row * step > g_layout.cell)
			return 0;
		size_t idx = (size_t) row * (size_t) g_layout.cols + (size_t) col;
		if (idx >= g_chunkStates.size() || g_chunkStates[idx] == CS_IDLE)
			return 0; // nothing verified for this chunk yet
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

	WNDCLASSA wc;
	memset(&wc, 0, sizeof(wc));
	wc.lpfnWndProc = wndProc;
wc.hInstance = hInstance;
	wc.hIcon = LoadIcon(NULL, IDI_APPLICATION);
	wc.hCursor = LoadCursor(NULL, IDC_ARROW);
	wc.hbrBackground = (HBRUSH) (COLOR_BTNFACE + 1);
wc.lpszClassName = "poclmembenchGui";
	RegisterClassA(&wc);

	HWND hwnd = CreateWindowExA(0, wc.lpszClassName, APP_TITLE,
			WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, WINDOW_W,
			WINDOW_H, NULL, NULL, hInstance, NULL);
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