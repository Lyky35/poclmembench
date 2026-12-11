# poclmembench
## GPU Memory Benchmark with a native Windows GUI

**poclmembench** fills your GPU's video memory chunk by chunk, measures how
fast each fill runs and verifies every byte afterwards, so you get a real
read/write bandwidth figure you can trust - not just a number.

The Windows build comes with a native GUI frontend, `poclmembench-gui.exe`,
a plain Win32 application without external UI dependencies; the same engine
is also available as a command line tool (`poclmembench.exe`) for Linux and
scripting.

Project inspired by delphi OclMemBench by duzenko
[https://github.com/duzenko/OpenclMemBench](https://github.com/duzenko/OpenclMemBench "github")

## Install

Standalone **executables** are provided in the
[Releases](https://github.com/Lyky35/poclmembench/releases) section:

| Archive | Content |
| ------- | ------- |
| `poclmembench-2.8-windows-x64.zip` | Windows GUI + CLI (statically linked) |

Both binaries are statically linked: the only runtime dependencies are the
usual Windows system DLLs and `OpenCL.dll` (shipped with every GPU driver).
The CUDA, ROCm and Vulkan backends load their driver libraries at runtime
(`nvcuda.dll`, `amdhip64.dll`, `vulkan-1.dll`), so no SDK has to be installed.
For other platforms, build from source (see **Build** below).

## The GUI

Launch `poclmembench-gui.exe` and you get:

* **GPU dropdown** - every detected OpenCL platform and device; the VRAM
  chunk map and the run are always for the selected device
* **Backend toggle** - `OpenCL` (any GPU), `CUDA` (NVIDIA), `ROCm` (AMD) or
  `Vulkan` (any Vulkan device). Options that are not available on the
  machine are disabled automatically; nothing else has to be configured
* **Chunk size dropdown** - 16 to 512 MB per chunk (default 128 MB); the
  number of chunks is derived from the device's total memory
* **Run / Stop button** - starts the benchmark; while a run is in progress
  the same button becomes *Stop* and halts the test after the current chunk
* **VRAM chunk map** in the style of the old Windows defragmenter: one block
  per chunk, the block layout adapts to the selected chunk size. Blocks are
  gray while waiting, light blue while the chunk is being benchmarked,
  green when it verified OK and red when it failed. Clicking a block shows
  the full detail line: speed, CRC vs. expected value, artifact count and
  position, driver errors and the OK/FAILED verdict
* **Lazy chunking checkbox** (bottom row, checked by default) - checked, the
  chunks are benchmarked one at a time in order (the standard behaviour);
  unchecked, the chunks are spread over one worker per CPU core and several
  chunks are filled at the same time. A red note marks the parallel mode as
  experimental
* **Log window** - collapsed by default, toggled with the *Log* button; it
  shows the same output the console tool produces
* **Log file** - every GUI run writes `poclmembench_<date>_<time>.log` into
  the folder the GUI was started from, headed by the version, the selected
  device and the timestamp, so results can be shared or compared later

## What is measured

Each chunk is filled with a canonical pattern - every 32-bit word equals
125 (bytes `7D 00 00 00` on little endian) - and timed with GPU timestamps
where available (host clock as fallback). After the fill, every chunk is
verified:

* **CRC** - the whole chunk is read back and its CRC-32 is compared with the
  expected value (a 16 MB chunk of canonical content is `0x12eb2da6`)
* **artifacts** - every 32-bit word must contain the written value; anything
  else is reported with its count and position
* **errors** - every driver call is checked; the failing call and its error
  code are reported

A passing chunk ends with `OK`, a failing one with `FAILED`, and the run
finishes with an overall `RESULT` line. The CLI additionally exits with
status `0` only when all chunks passed, so it can be used in scripts and CI.

## Backends

All backends are compiled into the binaries and talk to the driver through
libraries that are loaded at runtime:

* **OpenCL** - the default backend, works on every GPU with an OpenCL driver
* **CUDA** - the fill kernel is embedded as PTX text and JIT-compiled by the
  NVIDIA driver at runtime; works on Maxwell and newer GPUs with drivers
  from the CUDA 9.2 era or newer, no CUDA toolkit needed
* **ROCm** - talks to the HIP runtime (`hip.dll`/`amdhip64.dll` on Windows,
  `libamdhip64.so` on Linux); the fill is a single device-side pass and the
  chunks are allocated lazily while keeping `total/16` of the VRAM (minimum
  128 MB) free as headroom for the driver and the system
* **Vulkan** - talks to the Vulkan loader; the fill kernel is embedded as
  SPIR-V and compiled by the driver. Chunk buffers are sub-allocated inside
  slabs of device-local (VRAM) memory, dispatches are batched into as few
  submits as possible, and the log reports which memory type the chunks
  landed in plus a host-clock cross-check of the GPU timestamps

## Build

The project uses [CMake] and needs a C++11 compiler. The CLI target also
needs Boost (*program_options*); the GUI target needs only the OpenCL
headers/loader.

```sh
cmake -B build
cmake --build build --config Release
```

Cross-building the Windows GUI from Linux with mingw-w64:

```sh
./win32/build-gui.sh
```

The script generates the mingw import library for `OpenCL.dll` from
`win32/OpenCL.def` and links the exe statically. `ctest` runs the backend
self-tests (they skip when the matching device is absent).