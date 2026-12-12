cmake_minimum_required(VERSION 3.7)
project(poclmembench)

set (poclmembench_VERSION_MAJOR 2)
set (poclmembench_VERSION_MINOR 9)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include_directories("include")

find_package(OpenCL REQUIRED)

configure_file (
  "${PROJECT_SOURCE_DIR}/include/Version.h.in"
  "${PROJECT_BINARY_DIR}/Version.h"
)

# The CLI frontend needs Boost program_options; the GUI does not.
SET(Boost_USE_STATIC_LIBS ON)
find_package(Boost QUIET COMPONENTS program_options)
include_directories(${Boost_INCLUDE_DIRS} lib/embed-resource ${PROJECT_BINARY_DIR})

if(Boost_FOUND)
	add_executable(poclmembench src/main.cpp src/OclEngine.cpp src/DxgiVram.cpp src/ProgramOptions.cpp)
	target_link_libraries(poclmembench OpenCL::OpenCL Boost::program_options)
	if(WIN32)
		# free dedicated VRAM via DXGI (Windows only; the other platforms
		# compile DxgiVram.cpp to the inline fallbacks)
		target_link_libraries(poclmembench dxgi)
	endif()
else()
	message(WARNING "Boost program_options not found - skipping the CLI target poclmembench")
endif()

# Windows GUI frontend (proof of concept of the 2.0 WinGUI branch)
if(WIN32)
	# The ROCm backend loads the HIP runtime dynamically (amdhip64.dll /
	# libamdhip64.so), so the plain compiler builds it on every platform.
	set(GUI_SOURCES
		src/main_gui.cpp
		src/OclEngine.cpp
		src/DxgiVram.cpp
		src/CudaBackend.cpp
		src/VulkanBackend.cpp)
	list(APPEND GUI_SOURCES src/RocmBackend.cpp)

	add_executable(poclmembench-gui WIN32 ${GUI_SOURCES})
	target_link_libraries(poclmembench-gui OpenCL::OpenCL comctl32 dxgi)
	if(MINGW)
		# --allow-multiple-definition: cl2.hpp emits weak definitions of its
		# static members in every TU, COFF/ld needs help merging them.
		# -static: self contained exe without libwinpthread/libstdc++ DLLs
		target_link_options(poclmembench-gui PRIVATE -static
			-Wl,--allow-multiple-definition)
	endif()
endif()

if(Boost_FOUND)
	enable_testing()
	add_subdirectory(test)
endif()

# Vulkan backend test (POSIX): lists the Vulkan devices and runs a small
# capped benchmark on the first one. Skips with a passing result when no
# Vulkan device is present, so it is safe on machines without a GPU/driver.
if(UNIX)
	enable_testing()
	add_executable(vulkan_backend_test test/vulkan_test.cpp src/VulkanBackend.cpp)
	target_link_libraries(vulkan_backend_test OpenCL::OpenCL ${CMAKE_DL_LIBS})
	add_test(NAME vulkan_backend_test COMMAND vulkan_backend_test)
endif()

# ROCm backend test (POSIX): the backend loads the HIP runtime dynamically,
# so the plain compiler builds it; lists the AMD devices and runs a small
# capped benchmark on the first one. Skips with a passing result when no ROCm
# device is present, so it is safe without an AMD GPU/driver.
if(UNIX)
	enable_testing()
	add_executable(rocm_backend_test test/rocm_test.cpp src/RocmBackend.cpp)
	target_link_libraries(rocm_backend_test OpenCL::OpenCL ${CMAKE_DL_LIBS})
	add_test(NAME rocm_backend_test COMMAND rocm_backend_test)
endif()
