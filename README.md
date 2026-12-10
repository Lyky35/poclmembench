
# poclmembench
## Portable OpenCL Memory Benchmark 

**poclmemebench** benchmarks amd gpu memory, works on platforms:

*	Linux
*	MacOS
*	Windows

Project inspired by delphi OclMemBench by duzenko [https://github.com/duzenko/OpenclMemBench](https://github.com/duzenko/OpenclMemBench "github")  


## Install

Standalone **executables** are provided in the
[Releases](https://github.com/Lyky35/poclmembench/releases) section:

| Archive | Platform |
| ------- | -------- |
| `poclmembench_lin_0_93.tar.gz` | Linux |
| `poclmembench_win_0_93.zip` | Windows |

Download an archive for your operating system and unpack the content to a place
accessible from command line, or build it from source for other platforms
(see **Build** below).

## Usage

The **poclmembench** is a command line utility. This means you launch it either
from a Windows command prompt or Linux console, or create shortcuts to
predefined command lines using a Linux Bash script or Windows batch/cmd file.
For a full list of available command, please run

```sh
poclmembench --help
```

The process exits with status `0` when all chunks passed their checks and
with a non zero status when `FAILED` was reported, so it can be used
directly in scripts and CI.

## Verification

Every chunk is checked after it has been benchmarked:

*	**CRC** - the whole chunk is read back and its CRC-32 is compared with the expected value
*	**artifacts** - every 32 bit word must contain the value written by the kernel, anything else is reported with its count and position
*	**errors** - every OpenCL call (program build, kernel enqueue, event wait, profiling, read back, queue finish) must return `CL_SUCCESS`, the failing call and error code are printed

A passing chunk ends with `OK`, a failing one with `FAILED`, and the run
finishes with an overall `RESULT` line:

```
Chunk:   0 (   0- 128)MB Speed: 90.39 GByte/s crc:0x12eb2da6 OK
Chunk:   1 ( 128- 256)MB Speed: 90.35 GByte/s crc:0x05ec52d1 artifacts:2(first@1234) crc_mismatch(expected:0x12eb2da6) FAILED
RESULT: FAILED (1/2 chunks with crc/error/artifact problems)
```

## Windows GUI (2.4)

On Windows the project also builds a native GUI frontend, `poclmembench-gui.exe`,
a Win32 application without external UI dependencies:

*	**GPU dropdown** - all detected OpenCL platforms and devices
*	**backend toggle** - `OpenCL` (any GPU), `CUDA` (NVIDIA only), `ROCm`
	(AMD only) or `Vulkan` (any Vulkan device); options are disabled
	automatically when the backend is not available on the machine
*	**chunk size dropdown** - 16 to 512 MB per chunk
*	**Run test** button
*	**Lazy chunking** checkbox in the bottom row, checked by default - checked,
	the chunks are benchmarked one at a time in order (the standard behaviour);
	unchecked, the chunks are spread over one worker per CPU core and several
	chunks are filled at the same time. A red note next to the checkbox
	marks the parallel mode as experimental. The *Stop* button halts both
	modes
*	**VRAM chunk map** in the style of the old Windows defragmenter: one block
	per chunk of the selected device's memory, the block size adapts to the
	selected chunk size. Blocks are gray while waiting, light blue while the
	chunk is benchmarked, green when the chunk verified OK and red when it
	failed. Clicking a block shows the details you would get in the console:
	speed, CRC vs. expected, artifact count/position, OpenCL error and the
	OK/FAILED verdict
*	**log window** - collapsed by default, toggled with the *Log* button; it
	shows the same output the console tool produces

### Building the GUI

With CMake on Windows (the GUI needs only the OpenCL headers/loader, Boost is
required for the CLI target only):

```sh
cmake -B build
cmake --build build --config Release
```

Cross-building from Linux with mingw-w64:

```sh
./win32/build-gui.sh
```

The script generates the mingw import library for `OpenCL.dll` from
`win32/OpenCL.def` and links the exe statically, so the only runtime
dependencies are `OpenCL.dll` (shipped with every GPU driver) and the usual
Windows system DLLs.

### Backend notes

*	**OpenCL** - default, works on every GPU with an OpenCL driver
*	**CUDA** - the fill kernel is embedded as PTX text and JIT compiled by the
	NVIDIA driver at runtime (no CUDA toolkit needed at build or run time);
	requires an NVIDIA Turing or newer GPU and a driver from the CUDA 13.x
	era or newer. Regenerate the PTX with `win32/membench_fill.cu` when the
	kernel changes. The kernel writes `make_int4(125,125,125,125)` - a bare
	`(int4)125` cast does *not* broadcast on CUDA (it fills only the first
	word of each vector), which would not match the host reference
*	**ROCm** - implemented on the HIP runtime API. It is only compiled in when
	configured with `-DPOCLENGBENCH_ENABLE_ROCM=ON` **and** `hipcc` from the
	ROCm/HIP SDK is on the path: the backend contains `__global__` kernels, so
	CMake compiles `RocmBackend.cpp` separately with `hipcc` and links the
	HIP runtime (`amdhip64`). Without the option the GUI shows ROCm as
	unavailable, and a missing `hipcc` is reported as a clear configure error.
	The mingw cross build (`win32/build-gui.sh`) always produces the stub, so
	a working ROCm backend needs a native build on a machine with the HIP SDK.
	The fill kernel writes `make_int4(125,125,125,125)` (every 32 bit word =
	125), the same content as the OpenCL/Vulkan kernels. `ctest -R
	rocm_backend_test` runs the backend end to end and skips when no ROCm
	device is present
*	**Vulkan** - talks to the Vulkan loader (`vulkan-1.dll` on Windows,
	`libvulkan.so.1` on POSIX), loaded dynamically at runtime, so no Vulkan
	SDK or vendor driver is needed at build or link time. The fill kernel is
	embedded as SPIR-V (`win32/membench_fill.comp`, regenerated with
	`glslangValidator`) and compiled by the driver. Chunks are allocated in
	device local (VRAM) memory and timed with timestamp queries (host clock
	as fallback). The automated test `ctest -R vulkan_backend_test` runs the
	backend end to end and skips when no Vulkan device is present; it also
	works against software devices like lavapipe

## Build

This project uses [CMake] and needs a C++11 compiler, Boost (*program_options*)
and the OpenCL headers/loader.

1. Create a build directory.

```sh
mkdir build; cd build
```

2. Configure the project with CMake.

```sh
cmake ..
```

3. Build the project using CMake. This is a portable variant of `make`.

```sh
cmake --build .
```
   

## example
```sh
poclmembench -p 0 -d 0
```
![Linux Screeenshot](img/ScreenshotLin.png?raw=true "Linux Screenshot")
![MacOS Screeenshot](img/ScreenshotMac.png?raw=true "MacOS Screenshot")
![Windows Screeenshot](img/ScreenshotWin.png?raw=true "Windows Screenshot")


