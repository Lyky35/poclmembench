// ---------------------------------------------------------------------------
// poclmembench 2.0 WinGUI - native Windows GUI frontend (proof of concept)
//
// Win32 application without external UI dependencies. It reuses the OclEngine
// benchmark core: the engine output is captured through a std::streambuf and
// forwarded to the log window, the chunk observer callback will drive the
// VRAM chunk grid.
// ---------------------------------------------------------------------------
#include <windows.h>
#include <commctrl.h>
#include <ctype.h>
#include <cstring>
#include <exception>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "OclEngine.hpp"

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

// custom window messages
#define WM_APP_PLATFORMS (WM_APP + 1) /** enumeratePlatforms() finished */
#define WM_APP_LOG       (WM_APP + 2) /** one log line, LPARAM = new std::string* */
#define WM_APP_DONE      (WM_APP + 3) /** benchmark finished, wParam = result */

/** benchmark backends selectable in the GUI */
enum Backend {
	BACKEND_OPENCL = 0,
 BACKEND_CUDA = 1,
	BACKEND_ROCM = 2
};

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
static HWND g_chunkCombo = NULL;
static HWND g_runButton = NULL;
static HWND g_logButton = NULL;
static HWND g_logEdit = NULL;
static HWND g_status = NULL;
static HFONT g_logFont = NULL;

static std::vector<PlatformEntry> g_platforms; /** cached enumeration result */
static bool g_running = false;
static bool g_logVisible = false;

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
static void appendLog(const std::string &line) {
	if (!g_logEdit)
		return;
	int len = GetWindowTextLengthA(g_logEdit);
	SendMessageA(g_logEdit, EM_SETSEL, (WPARAM) len, (LPARAM) len);
	SendMessageA(g_logEdit, EM_REPLACESEL, FALSE, (LPARAM) line.c_str());
	SendMessageA(g_logEdit, EM_SCROLLCARET, 0, 0);
}

static void setStatus(const char *text) {
	if (g_status)
		SendMessageA(g_status, SB_SETTEXTA, 0, (LPARAM) text);
}

static void setLogVisible(bool visible) {
	g_logVisible = visible;
	ShowWindow(g_logEdit, visible ? SW_SHOWNORMAL : SW_HIDE);
	SetWindowTextA(g_logButton, visible ? "Log  \x96  hide" : "Log  \x96  show");
}

static Backend selectedBackend() {
	if (SendMessage(g_radioCuda, BM_GETCHECK, 0, 0) == BST_CHECKED)
		return BACKEND_CUDA;
	if (SendMessage(g_radioRocm, BM_GETCHECK, 0, 0) == BST_CHECKED)
		return BACKEND_ROCM;
	return BACKEND_OPENCL;
}

static const char *backendName(Backend b) {
	switch (b) {
	case BACKEND_CUDA: return "CUDA";
	case BACKEND_ROCM: return "ROCm";
	default: return "OpenCL";
	}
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
		if (pending.empty() || !hwnd) {
			pending.clear();
			return;
		}
		if (!pending.empty() && pending[pending.size() - 1] == '\r')
			pending.erase(pending.size() - 1);
		std::string *copy = new std::string(pending);
		PostMessageA(hwnd, WM_APP_LOG, 0, (LPARAM) copy);
		pending.clear();
	}

	HWND hwnd = NULL;
	std::string pending;
};

// ------------------------------------------------------------- worker threads

struct BenchJob {
	HWND hwnd;
	int platform;
	int device;
	Backend backend;
	int chunkMB;
	int repeats;
};

/** benchmark worker: runs the engine and streams its output to the GUI */
static DWORD WINAPI benchThread(LPVOID param) {
	std::unique_ptr<BenchJob> job(static_cast<BenchJob *> (param));
	LogStreamBuf buf;
	buf.attach(job->hwnd);

	{
		std::ostream os(&buf);
		try {
			if (job->backend != BACKEND_OPENCL) {
				os << "Backend " << backendName(job->backend)
						<< " is not available in this build, falling back to OpenCL"
						<< std::endl;
			}
			OclEngine engine(job->platform, job->device, os);
			os << "Selected device: " << engine.deviceName() << " ("
					<< engine.globalMemory() / (1024ull * 1024ull * 1024ull)
					<< " GB global memory)" << std::endl;
			engine.clinfo(os);
			int result = engine.RunBench1("membench_write", job->chunkMB,
					job->repeats);
			PostMessageA(job->hwnd, WM_APP_DONE, result, 0);
		} catch (const std::exception &e) {
			os << "ERROR: " << e.what() << std::endl;
			PostMessageA(job->hwnd, WM_APP_DONE, 1, 0);
		} catch (...) {
			os << "ERROR: unknown exception" << std::endl;
			PostMessageA(job->hwnd, WM_APP_DONE, 1, 0);
		}
	}
	return 0;
}

/** OpenCL enumeration runs off the UI thread so a broken driver can't hang it */
static DWORD WINAPI enumThread(LPVOID param) {
	(void) param;
	std::vector<PlatformEntry> *box =
			new std::vector<PlatformEntry>(OclEngine::enumeratePlatforms());
	PostMessageA(g_main, WM_APP_PLATFORMS, 0, (LPARAM) box);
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
	} else {
		EnableWindow(g_runButton, FALSE);
		setStatus("No OpenCL platforms found");
	}
}

// ----------------------------------------------------------------- run logic

static void startBenchmark() {
	if (g_running)
		return;
	int p = (int) SendMessageA(g_platformCombo, CB_GETCURSEL, 0, 0);
	int d = (int) SendMessageA(g_deviceCombo, CB_GETCURSEL, 0, 0);
	if (p == CB_ERR || d == CB_ERR) {
		setStatus("Select a platform and a device first");
		return;
	}
	int chunkSel = (int) SendMessageA(g_chunkCombo, CB_GETCURSEL, 0, 0);
	int chunkMB = (int) SendMessageA(g_chunkCombo, CB_GETITEMDATA,
			(WPARAM) chunkSel, 0);
	if (chunkMB <= 0)
		chunkMB = CHUNK_SIZE_DEFAULT;

	Backend backend = selectedBackend();
	g_running = true;
	EnableWindow(g_runButton, FALSE);
	setLogVisible(true);
	setStatus("Running benchmark...");

	appendLog("================================================================");
	appendLog("Run: platform " + std::to_string(p) + ", device "
			+ std::to_string(d) + ", backend " + backendName(backend)
			+ ", chunk " + std::to_string(chunkMB) + " MB, repeats "
			+ std::to_string(BENCH_REPEATS));

	BenchJob *job = new BenchJob;
	job->hwnd = g_main;
	job->platform = p;
	job->device = d;
	job->backend = backend;
	job->chunkMB = chunkMB;
	job->repeats = BENCH_REPEATS;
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
			CBS_DROPDOWNLIST | WS_VSCROLL, 475, 12, 290, 300, hwnd,
			ID_DEVICE_COMBO, uiFont);

	// --- row 2: backend toggle group
	makeControl("BUTTON", "Test backend", BS_GROUPBOX, 12, 42, 252, 42, hwnd,
			0, uiFont);
	g_radioOpencl = makeControl("BUTTON", "OpenCL",
			BS_AUTORADIOBUTTON | WS_GROUP, 26, 60, 70, 18, hwnd, ID_RADIO_OPENCL,
			uiFont);
	g_radioCuda = makeControl("BUTTON", "CUDA", BS_AUTORADIOBUTTON, 100, 60,
			60, 18, hwnd, ID_RADIO_CUDA, uiFont);
	g_radioRocm = makeControl("BUTTON", "ROCm", BS_AUTORADIOBUTTON, 164, 60,
			70, 18, hwnd, ID_RADIO_ROCM, uiFont);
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
	g_logButton = makeControl("BUTTON", "Log  \x96  show", BS_PUSHBUTTON, 610,
			54, 155, 28, hwnd, ID_LOG_BUTTON, uiFont);
	EnableWindow(g_runButton, FALSE); // until platforms are enumerated

	// --- log window (hidden until toggled)
	g_logEdit = makeControl("EDIT", "",
			ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL | WS_HSCROLL,
			12, 366, 753, 160, hwnd, ID_LOG_EDIT, g_logFont);

	// --- status bar
	g_status = makeControl(STATUSCLASSNAME, "",
			SBARS_SIZEGRIP | SBARS_TOOLTIPS, 0, WINDOW_H - 60, WINDOW_W, 24,
			hwnd, ID_STATUS, uiFont);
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
		// keep the status bar glued to the bottom edge
		if (g_status) {
			RECT rc;
			GetClientRect(hwnd, &rc);
			int h = 24;
			MoveWindow(g_status, 0, rc.bottom - h, rc.right, h, TRUE);
		}
		return 0;
	}

	case WM_COMMAND: {
		int id = LOWORD(wParam);
		int code = HIWORD(wParam);
		if (id == ID_RUN_BUTTON && code == BN_CLICKED) {
			startBenchmark();
			return 0;
		}
		if (id == ID_LOG_BUTTON && code == BN_CLICKED) {
			setLogVisible(!g_logVisible);
			return 0;
		}
		if (id == ID_PLATFORM_COMBO && code == CBN_SELCHANGE) {
			fillDeviceCombo((int) SendMessageA(g_platformCombo, CB_GETCURSEL, 0,
					0));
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
		appendLog(*line);
		return 0;
	}

	case WM_APP_DONE: {
		g_running = false;
		EnableWindow(g_runButton, TRUE);
		setStatus(wParam == 0 ? "RESULT: OK" : "RESULT: FAILED");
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