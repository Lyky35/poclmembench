cmake_minimum_required(VERSION 3.7)
project(poclmembench)

set (poclmembench_VERSION_MAJOR 2)
set (poclmembench_VERSION_MINOR 0)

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
	add_executable(poclmembench src/main.cpp src/OclEngine.cpp src/ProgramOptions.cpp)
	target_link_libraries(poclmembench OpenCL::OpenCL Boost::program_options)
else()
	message(WARNING "Boost program_options not found - skipping the CLI target poclmembench")
endif()

# The ROCm (AMD/HIP) backend is opt-in: it needs the ROCm/HIP SDK and the
# hipcc compiler. When it is off, RocmBackend.cpp is compiled as a stub that
# reports "not available" and the GUI disables the ROCm option.
option(POCLENGBENCH_ENABLE_ROCM "Build the ROCm (AMD/HIP) backend, needs the HIP SDK and hipcc" OFF)

# Windows GUI frontend (proof of concept of the 2.0 WinGUI branch)
if(WIN32)
	# The ROCm backend contains __global__ kernels and the HIP runtime API, so
	# it has to be compiled with hipcc instead of the plain C++ compiler. With
	# the option on it is compiled separately with hipcc and linked in; with the
	# option off the plain compiler builds the stub. Note: the mingw cross build
	# (win32/build-gui.sh) always uses the stub - a real ROCm backend needs a
	# native build with the HIP SDK.
	set(GUI_SOURCES
		src/main_gui.cpp
		src/OclEngine.cpp
		src/CudaBackend.cpp
		src/VulkanBackend.cpp)
	if(POCLENGBENCH_ENABLE_ROCM)
		find_program(POCL_HIPCC NAMES hipcc)
		if(NOT POCL_HIPCC)
			message(FATAL_ERROR "POCLENGBENCH_ENABLE_ROCM=ON but hipcc was not found - install the ROCm/HIP SDK")
		endif()
		set(ROCM_BACKEND_OBJ ${CMAKE_CURRENT_BINARY_DIR}/RocmBackend.hip.o)
		add_custom_command(OUTPUT ${ROCM_BACKEND_OBJ}
			COMMAND ${POCL_HIPCC} -std=c++11 -O2 -DPOCLENGBENCH_ENABLE_ROCM
				-I${CMAKE_CURRENT_SOURCE_DIR}/include
				-I${OpenCL_INCLUDE_DIRS}
				-c ${CMAKE_CURRENT_SOURCE_DIR}/src/RocmBackend.cpp
				-o ${ROCM_BACKEND_OBJ}
			DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/RocmBackend.cpp
			COMMENT "Compiling the ROCm backend with hipcc")
		list(APPEND GUI_SOURCES ${ROCM_BACKEND_OBJ})
	else()
		list(APPEND GUI_SOURCES src/RocmBackend.cpp)
	endif()

	add_executable(poclmembench-gui WIN32 ${GUI_SOURCES})
	target_link_libraries(poclmembench-gui OpenCL::OpenCL comctl32)
	if(POCLENGBENCH_ENABLE_ROCM)
		# link the HIP runtime that provides hipMalloc/hipMemcpy/...; the library
		# name differs per platform (amdhip64 on ROCm Linux)
		find_library(ROCM_HIP_LIBRARY NAMES amdhip64 hipapi)
		if(ROCM_HIP_LIBRARY)
			target_link_libraries(poclmembench-gui ${ROCM_HIP_LIBRARY})
		else()
			message(WARNING "ROCm enabled but no HIP runtime library (amdhip64) found - linking the GUI may fail")
		endif()
	endif()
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

# ROCm backend test (POSIX, only with -DPOCLENGBENCH_ENABLE_ROCM=ON): compiles
# the backend with hipcc (it has __global__ kernels), lists the AMD devices and
# runs a small capped benchmark on the first one. Skips with a passing result
# when no ROCm device is present, so it is safe without an AMD GPU.
if(UNIX AND POCLENGBENCH_ENABLE_ROCM)
	enable_testing()
	find_program(POCL_HIPCC NAMES hipcc)
	if(NOT POCL_HIPCC)
		message(FATAL_ERROR "POCLENGBENCH_ENABLE_ROCM=ON but hipcc was not found - install the ROCm/HIP SDK")
	endif()
	set(ROCM_TEST_OBJ ${CMAKE_CURRENT_BINARY_DIR}/RocmBackend.hip.o)
	add_custom_command(OUTPUT ${ROCM_TEST_OBJ}
		COMMAND ${POCL_HIPCC} -std=c++11 -O2 -DPOCLENGBENCH_ENABLE_ROCM
			-I${CMAKE_CURRENT_SOURCE_DIR}/include
			-I${OpenCL_INCLUDE_DIRS}
			-c ${CMAKE_CURRENT_SOURCE_DIR}/src/RocmBackend.cpp
			-o ${ROCM_TEST_OBJ}
		DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/RocmBackend.cpp
		COMMENT "Compiling the ROCm backend with hipcc")
	add_executable(rocm_backend_test test/rocm_test.cpp ${ROCM_TEST_OBJ})
	target_link_libraries(rocm_backend_test OpenCL::OpenCL ${CMAKE_DL_LIBS})
	find_library(ROCM_HIP_LIBRARY NAMES amdhip64)
	if(ROCM_HIP_LIBRARY)
		target_link_libraries(rocm_backend_test ${ROCM_HIP_LIBRARY})
	endif()
	add_test(NAME rocm_backend_test COMMAND rocm_backend_test)
endif()
