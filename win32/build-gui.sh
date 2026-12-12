#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Cross-build poclmembench-gui.exe (Windows x64) from Linux with mingw-w64.
#
# Needs: x86_64-w64-mingw32-g++, x86_64-w64-mingw32-dlltool and OpenCL C
# headers (from the CUDA toolkit or any OpenCL SDK). OpenCL.dll itself is
# shipped with every GPU driver; the mingw import library is generated here
# from win32/OpenCL.def.
#
# Usage: ./win32/build-gui.sh
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD=${BUILD:-build_win}
CXX=x86_64-w64-mingw32-g++
DLLTOOL=x86_64-w64-mingw32-dlltool
STRIP=x86_64-w64-mingw32-strip
# OpenCL C headers; adjust CL_INCDIR if your toolkit lives elsewhere
CL_INCDIR=${CL_INCDIR:-/opt/cuda/targets/x86_64-linux/include}

if [ ! -f "$CL_INCDIR/CL/cl.h" ]; then
	echo "error: OpenCL headers not found in $CL_INCDIR (set CL_INCDIR)" >&2
	exit 1
fi

mkdir -p "$BUILD"

# mingw import library for OpenCL.dll
# (named libopencl.a in lower case: on Linux ld maps -lopencl to libopencl.a)
if [ ! -f "$BUILD/libopencl.a" ]; then
	echo "generating $BUILD/libopencl.a from win32/OpenCL.def"
	"$DLLTOOL" --output-lib "$BUILD/libopencl.a" --dllname OpenCL.dll \
		--input-def win32/OpenCL.def
fi

SOURCES=(src/main_gui.cpp src/OclEngine.cpp src/DxgiVram.cpp src/CudaBackend.cpp src/RocmBackend.cpp src/VulkanBackend.cpp)
OBJECTS=()
for src in "${SOURCES[@]}"; do
	obj="$BUILD/$(basename "$src" .cpp).gui.o"
	echo "compiling $src"
	"$CXX" -std=c++11 -O2 -c "$src" -Iinclude -I"$BUILD" -I"$CL_INCDIR" -o "$obj"
	OBJECTS+=("$obj")
done

echo "linking $BUILD/poclmembench-gui.exe"
# --allow-multiple-definition: cl2.hpp emits weak definitions of its static
# members in every TU, COFF/ld needs help merging them.
# -static: self contained exe, no libwinpthread/libstdc++ DLLs needed
"$CXX" -mwindows -static -o "$BUILD/poclmembench-gui.exe" "${OBJECTS[@]}" \
	-L"$BUILD" -lopencl -lcomctl32 -ldxgi -Wl,--allow-multiple-definition
"$STRIP" "$BUILD/poclmembench-gui.exe"

echo "done: $BUILD/poclmembench-gui.exe"