// ---------------------------------------------------------------------------
// poclmembench WinGUI - Vulkan memory benchmark backend
//
// Talks to the Vulkan loader which is loaded dynamically at runtime
// (vulkan-1.dll on Windows, libvulkan.so.1 on POSIX), so linking needs no
// Vulkan SDK and no vendor driver. The fill kernel arrives as embedded
// SPIR-V (see src/VulkanKernelSPIRV.hpp) and is compiled by the driver when
// the shader module is created.
//
// The chunk loop, output format and verification mirror cudaBackend::run():
// every chunk buffer is allocated right before the chunk is benchmarked, so
// the device memory grows chunk by chunk instead of being committed all at
// once up front; every chunk is warmed up, timed with timestamp queries
// (host clock as fallback), read back and checked with a CRC and an
// artifact scan.
// ---------------------------------------------------------------------------
#define VK_NO_PROTOTYPES 1 /** only the PFN_ typedefs, no link time deps */
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE ModuleHandle;
#else
#include <dlfcn.h>
typedef void *ModuleHandle;
#endif

#include "VulkanBackend.hpp"
#include "Crc32.hpp"
#include "VramPolicy.hpp"
#include "VulkanKernelSPIRV.hpp"
#include "FailCluster.hpp"

namespace {

// ------------------------------------------------------- Vulkan loader API
/** all loader entry points used by the backend */
struct VkApi {
	ModuleHandle module;
	PFN_vkCreateInstance vkCreateInstance;
	PFN_vkDestroyInstance vkDestroyInstance;
	PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices;
	PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties;
	PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties;
	PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties;
	PFN_vkCreateDevice vkCreateDevice;
	PFN_vkDestroyDevice vkDestroyDevice;
	PFN_vkGetDeviceQueue vkGetDeviceQueue;
	PFN_vkCreateShaderModule vkCreateShaderModule;
	PFN_vkDestroyShaderModule vkDestroyShaderModule;
	PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout;
	PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout;
	PFN_vkCreatePipelineLayout vkCreatePipelineLayout;
	PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout;
	PFN_vkCreateDescriptorPool vkCreateDescriptorPool;
	PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool;
	PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets;
	PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets;
	PFN_vkCreateComputePipelines vkCreateComputePipelines;
	PFN_vkDestroyPipeline vkDestroyPipeline;
	PFN_vkCreateBuffer vkCreateBuffer;
	PFN_vkDestroyBuffer vkDestroyBuffer;
	PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
	PFN_vkAllocateMemory vkAllocateMemory;
	PFN_vkFreeMemory vkFreeMemory;
	PFN_vkBindBufferMemory vkBindBufferMemory;
	PFN_vkCreateCommandPool vkCreateCommandPool;
	PFN_vkDestroyCommandPool vkDestroyCommandPool;
	PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers;
	PFN_vkCreateFence vkCreateFence;
	PFN_vkDestroyFence vkDestroyFence;
	PFN_vkResetFences vkResetFences;
	PFN_vkQueueSubmit vkQueueSubmit;
	PFN_vkWaitForFences vkWaitForFences;
	PFN_vkDeviceWaitIdle vkDeviceWaitIdle;
	PFN_vkResetCommandBuffer vkResetCommandBuffer;
	PFN_vkBeginCommandBuffer vkBeginCommandBuffer;
	PFN_vkEndCommandBuffer vkEndCommandBuffer;
	PFN_vkCmdResetQueryPool vkCmdResetQueryPool;
	PFN_vkCmdBindPipeline vkCmdBindPipeline;
	PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets;
	PFN_vkCmdPushConstants vkCmdPushConstants;
	PFN_vkCmdDispatch vkCmdDispatch;
	PFN_vkCmdCopyBuffer vkCmdCopyBuffer;
	PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier;
	PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp;
	PFN_vkCreateQueryPool vkCreateQueryPool;
	PFN_vkDestroyQueryPool vkDestroyQueryPool;
	PFN_vkGetQueryPoolResults vkGetQueryPoolResults;
	PFN_vkMapMemory vkMapMemory;
	PFN_vkUnmapMemory vkUnmapMemory;
	PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties;
	PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr;
	/** resolved through vkGetDeviceProcAddr when the device exposes
	 * VK_KHR_buffer_device_address, NULL otherwise: the GPU address of
	 * every chunk buffer, used by the VRAM diagnostics */
	PFN_vkGetBufferDeviceAddress vkGetBufferDeviceAddress;

	VkApi() :
			module(NULL), vkCreateInstance(NULL), vkDestroyInstance(NULL),
			vkEnumeratePhysicalDevices(NULL), vkGetPhysicalDeviceProperties(
					NULL), vkGetPhysicalDeviceMemoryProperties(NULL),
			vkGetPhysicalDeviceQueueFamilyProperties(NULL), vkCreateDevice(
					NULL), vkDestroyDevice(NULL), vkGetDeviceQueue(NULL),
			vkCreateShaderModule(NULL), vkDestroyShaderModule(NULL),
			vkCreateDescriptorSetLayout(NULL), vkDestroyDescriptorSetLayout(
					NULL), vkCreatePipelineLayout(NULL), vkDestroyPipelineLayout(
					NULL), vkCreateDescriptorPool(NULL), vkDestroyDescriptorPool(
					NULL), vkAllocateDescriptorSets(NULL),
			vkUpdateDescriptorSets(NULL), vkCreateComputePipelines(NULL),
			vkDestroyPipeline(NULL), vkCreateBuffer(NULL), vkDestroyBuffer(
					NULL), vkGetBufferMemoryRequirements(NULL),
			vkAllocateMemory(NULL), vkFreeMemory(NULL), vkBindBufferMemory(
					NULL), vkCreateCommandPool(NULL), vkDestroyCommandPool(
					NULL), vkAllocateCommandBuffers(NULL), vkCreateFence(NULL),
			vkDestroyFence(NULL), vkResetFences(NULL), vkQueueSubmit(NULL),
			vkWaitForFences(NULL), vkResetCommandBuffer(NULL),
			vkBeginCommandBuffer(NULL), vkEndCommandBuffer(NULL),
			vkCmdResetQueryPool(NULL),
			vkCmdBindPipeline(NULL), vkCmdBindDescriptorSets(NULL),
			vkCmdPushConstants(NULL), vkCmdDispatch(NULL), vkCmdCopyBuffer(
					NULL), vkCmdPipelineBarrier(NULL), vkCmdWriteTimestamp(
					NULL), vkCreateQueryPool(NULL), vkDestroyQueryPool(NULL),
			vkGetQueryPoolResults(NULL), vkMapMemory(NULL), vkUnmapMemory(
					NULL), vkEnumerateDeviceExtensionProperties(NULL),
			vkGetDeviceProcAddr(NULL), vkGetBufferDeviceAddress(NULL) {
	}

	void unload() {
#ifdef _WIN32
		if (module)
			FreeLibrary(module);
#else
		if (module)
			dlclose(module);
#endif
		module = NULL;
	}

	bool load() {
		if (module)
			return true;
#ifdef _WIN32
		module = LoadLibraryA("vulkan-1.dll");
#else
		module = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
		if (!module)
			module = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
#endif
		if (!module)
			return false;
		loadAll();
		return true;
	}

private:
	static void *getSym(ModuleHandle m, const char *name) {
#ifdef _WIN32
		return (void *) GetProcAddress(m, name);
#else
		return dlsym(m, name);
#endif
	}

	/** fetch one entry point, bail out when it is missing */
#define LOADVK(fname) \
	fname = (PFN_##fname) getSym(module, #fname); \
	if (!fname) { \
		unload(); \
		return; \
	}

	void loadAll() {
		LOADVK(vkCreateInstance)
		LOADVK(vkDestroyInstance)
		LOADVK(vkEnumeratePhysicalDevices)
		LOADVK(vkGetPhysicalDeviceProperties)
		LOADVK(vkGetPhysicalDeviceMemoryProperties)
		LOADVK(vkGetPhysicalDeviceQueueFamilyProperties)
		LOADVK(vkCreateDevice)
		LOADVK(vkDestroyDevice)
		LOADVK(vkGetDeviceQueue)
		LOADVK(vkCreateShaderModule)
		LOADVK(vkDestroyShaderModule)
		LOADVK(vkCreateDescriptorSetLayout)
		LOADVK(vkDestroyDescriptorSetLayout)
		LOADVK(vkCreatePipelineLayout)
		LOADVK(vkDestroyPipelineLayout)
		LOADVK(vkCreateDescriptorPool)
		LOADVK(vkDestroyDescriptorPool)
		LOADVK(vkAllocateDescriptorSets)
		LOADVK(vkUpdateDescriptorSets)
		LOADVK(vkCreateComputePipelines)
		LOADVK(vkDestroyPipeline)
		LOADVK(vkCreateBuffer)
		LOADVK(vkDestroyBuffer)
		LOADVK(vkGetBufferMemoryRequirements)
		LOADVK(vkAllocateMemory)
		LOADVK(vkFreeMemory)
		LOADVK(vkBindBufferMemory)
		LOADVK(vkCreateCommandPool)
		LOADVK(vkDestroyCommandPool)
		LOADVK(vkAllocateCommandBuffers)
		LOADVK(vkCreateFence)
		LOADVK(vkDestroyFence)
		LOADVK(vkResetFences)
		LOADVK(vkQueueSubmit)
		LOADVK(vkWaitForFences)
		LOADVK(vkDeviceWaitIdle)
		LOADVK(vkResetCommandBuffer)
		LOADVK(vkBeginCommandBuffer)
		LOADVK(vkEndCommandBuffer)
		LOADVK(vkCmdResetQueryPool)
		LOADVK(vkCmdBindPipeline)
		LOADVK(vkCmdBindDescriptorSets)
		LOADVK(vkCmdPushConstants)
		LOADVK(vkCmdDispatch)
		LOADVK(vkCmdCopyBuffer)
		LOADVK(vkCmdPipelineBarrier)
		LOADVK(vkCmdWriteTimestamp)
		LOADVK(vkCreateQueryPool)
		LOADVK(vkDestroyQueryPool)
		LOADVK(vkGetQueryPoolResults)
		LOADVK(vkMapMemory)
		LOADVK(vkUnmapMemory)
		/** core 1.0 functions every loader exports; vkGetBufferDeviceAddress
		 * is an extension entry point and is resolved per device later */
		LOADVK(vkEnumerateDeviceExtensionProperties)
		LOADVK(vkGetDeviceProcAddr)
	}
#undef LOADVK
};

VkApi g_vk;

/** value written by the fill kernel, 125 = every int32 word equals 125 */
const unsigned int FILL_VALUE = 125;
const unsigned BLOCK_SIZE = 256;

std::string toHex(uint32_t value) {
	std::ostringstream os;
	os << "0x" << std::hex << std::setw(8) << std::setfill('0') << value;
	return os.str();
}

/** human readable vendor name for the well known PCI vendor IDs */
std::string vendorName(uint32_t vendorId) {
	switch (vendorId) {
	case 0x10DE:
		return "NVIDIA Corporation";
	case 0x1002:
		return "AMD";
	case 0x8086:
		return "Intel";
	case 0x15AD:
		return "VMware";
	case 0x1AF4:
		return "Red Hat (virtio-gpu)";
	case 0x13B5:
		return "Arm";
	case 0x5143:
		return "Qualcomm";
	case 0x106B:
		return "Apple";
	default: {
		std::ostringstream os;
		os << "vendor 0x" << std::hex << std::setw(4) << std::setfill('0')
				<< vendorId;
		return os.str();
	}
	}
}

/** sum of the device local memory heaps, the "VRAM" of a Vulkan device */
unsigned long long deviceLocalBytes(
		const VkPhysicalDeviceMemoryProperties &mem) {
	unsigned long long bytes = 0;
	for (uint32_t h = 0; h < mem.memoryHeapCount; h++)
		if (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
			bytes += (unsigned long long) mem.memoryHeaps[h].size;
	if (bytes == 0) /** unusual: no device local heap, fall back to all */
		for (uint32_t h = 0; h < mem.memoryHeapCount; h++)
			bytes += (unsigned long long) mem.memoryHeaps[h].size;
	return bytes;
}

/**
 * Order the physical devices the same way everywhere: discrete GPUs first,
 * integrated GPUs (the iGPU of a CPU with graphics) after them, software
 * fallbacks (WARP, llvmpipe, ...) last. Both enumerate() and run() call
 * this, so the index the GUI maps a device name onto is the index run()
 * uses. The discrete-first ranking matters on machines with both a dGPU
 * and an iGPU: the GUI defaults to the first entry, and benchmarking the
 * iGPU instead of the dGPU reads as a device that is "much too slow".
 */
void sortGpusFirst(std::vector<VkPhysicalDevice> &devices) {
	std::vector<uint32_t> rank(devices.size(), 0);
	for (size_t i = 0; i < devices.size(); i++) {
		VkPhysicalDeviceProperties props;
		memset(&props, 0, sizeof(props));
		g_vk.vkGetPhysicalDeviceProperties(devices[i], &props);
		if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
			rank[i] = 2;
		else if (props.deviceType
				== VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
			rank[i] = 1;
		else
			rank[i] = 0; /** CPU, virtual or unknown */
	}
	std::vector<size_t> order(devices.size());
	for (size_t i = 0; i < order.size(); i++)
		order[i] = i;
	std::stable_sort(order.begin(), order.end(),
			[&rank](size_t a, size_t b) { return rank[a] > rank[b]; });
	std::vector<VkPhysicalDevice> sorted(devices.size());
	for (size_t i = 0; i < sorted.size(); i++)
		sorted[i] = devices[order[i]];
	devices.swap(sorted);
}

/**
 * All Vulkan objects created by run(), destroyed together on every exit
 * path so the error handling stays linear.
 */
struct VulkanSession {
	VkInstance instance = VK_NULL_HANDLE;
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	uint32_t queueFamily = 0;
	VkCommandPool commandPool = VK_NULL_HANDLE;
	VkShaderModule shader = VK_NULL_HANDLE;
	VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
	VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
	VkPipeline pipeline = VK_NULL_HANDLE;
	VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
	VkQueryPool queryPool = VK_NULL_HANDLE; /** NULL when no timestamp support */
	std::vector<VkBuffer> buffers;
	/** GPU address of every chunk buffer (0 = unknown), parallel to
	 * buffers, for the VRAM diagnostics */
	std::vector<uint64_t> bufAddrs;
	/** slab suballocation: the chunk buffers are bound at offsets inside
	 * larger device memory slabs, so a driver memory allocation (which
	 * costs milliseconds on Windows) is paid once per slab - four chunks -
	 * instead of once per chunk */
	std::vector<VkDeviceMemory> slabs;
	VkDeviceMemory slabMem = VK_NULL_HANDLE; /** current slab, NULL if none */
	size_t slabSize = 0; /** allocation size of the current slab */
	size_t slabUsed = 0; /** bytes used at the front of the current slab */
	VkBuffer staging = VK_NULL_HANDLE;
	VkDeviceMemory stagingMemory = VK_NULL_HANDLE;

	void release() {
		for (size_t i = 0; i < buffers.size(); i++)
			if (buffers[i] != VK_NULL_HANDLE)
				g_vk.vkDestroyBuffer(device, buffers[i], NULL);
		for (size_t i = 0; i < slabs.size(); i++)
			g_vk.vkFreeMemory(device, slabs[i], NULL);
		if (staging != VK_NULL_HANDLE) {
			g_vk.vkDestroyBuffer(device, staging, NULL);
			g_vk.vkFreeMemory(device, stagingMemory, NULL);
		}
		if (queryPool != VK_NULL_HANDLE)
			g_vk.vkDestroyQueryPool(device, queryPool, NULL);
		/** descriptor sets belong to the pool, only the pool is destroyed */
		if (descriptorPool != VK_NULL_HANDLE)
			g_vk.vkDestroyDescriptorPool(device, descriptorPool, NULL);
		if (pipeline != VK_NULL_HANDLE)
			g_vk.vkDestroyPipeline(device, pipeline, NULL);
		if (pipelineLayout != VK_NULL_HANDLE)
			g_vk.vkDestroyPipelineLayout(device, pipelineLayout, NULL);
		if (descriptorSetLayout != VK_NULL_HANDLE)
			g_vk.vkDestroyDescriptorSetLayout(device, descriptorSetLayout,
					NULL);
		if (shader != VK_NULL_HANDLE)
			g_vk.vkDestroyShaderModule(device, shader, NULL);
		/** command buffers belong to the pool, only the pool is destroyed */
		if (commandPool != VK_NULL_HANDLE)
			g_vk.vkDestroyCommandPool(device, commandPool, NULL);
		if (device != VK_NULL_HANDLE)
			g_vk.vkDestroyDevice(device, NULL);
		if (instance != VK_NULL_HANDLE)
			g_vk.vkDestroyInstance(instance, NULL);
	}
};

}

// ---------------------------------------------------------------------------
namespace vulkanBackend {

bool compiledIn() {
	return true; // the loader is loaded dynamically, always available in code
}

bool available() {
	if (!g_vk.load())
		return false;
	VkInstanceCreateInfo ic;
	memset(&ic, 0, sizeof(ic));
	ic.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	VkInstance instance = VK_NULL_HANDLE;
	if (g_vk.vkCreateInstance(&ic, NULL, &instance) != VK_SUCCESS)
		return false;
	uint32_t count = 0;
	g_vk.vkEnumeratePhysicalDevices(instance, &count, NULL);
	g_vk.vkDestroyInstance(instance, NULL);
	return count > 0;
}

std::vector<BackendDeviceInfo> enumerate() {
	std::vector<BackendDeviceInfo> list;
	if (!g_vk.load())
		return list;
	VkInstanceCreateInfo ic;
	memset(&ic, 0, sizeof(ic));
	ic.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	VkInstance instance = VK_NULL_HANDLE;
	if (g_vk.vkCreateInstance(&ic, NULL, &instance) != VK_SUCCESS)
		return list;
	uint32_t count = 0;
	g_vk.vkEnumeratePhysicalDevices(instance, &count, NULL);
	if (count > 0) {
		std::vector<VkPhysicalDevice> devices(count);
		g_vk.vkEnumeratePhysicalDevices(instance, &count, devices.data());
		sortGpusFirst(devices);
		for (uint32_t i = 0; i < count; i++) {
			VkPhysicalDeviceProperties props;
			memset(&props, 0, sizeof(props));
			g_vk.vkGetPhysicalDeviceProperties(devices[i], &props);
			VkPhysicalDeviceMemoryProperties mem;
			memset(&mem, 0, sizeof(mem));
			g_vk.vkGetPhysicalDeviceMemoryProperties(devices[i], &mem);
			BackendDeviceInfo info;
			info.name = props.deviceName;
			info.vendor = vendorName(props.vendorID);
			info.globalMem = deviceLocalBytes(mem);
			/** Vulkan has no free-memory query, the map plans over the
			 * heap size and the run reserves the headroom itself */
			info.freeMem = 0;
			info.isGpu = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
					|| props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
			info.kind = BACKEND_VULKAN;
			list.push_back(info);
		}
	}
	g_vk.vkDestroyInstance(instance, NULL);
	return list;
}

int run(int deviceIdx, int chunkMB, int repeats, std::ostream &out,
		const ChunkObserver &observer, int maxChunks, int parallel,
		int stress) {
	if (chunkMB <= 0 || repeats <= 0) {
		out << "FAILED (invalid chunk size or repeats)" << std::endl;
		return 1;
	}
	if (!g_vk.load()) {
		out << "FAILED (Vulkan loader could not be loaded)" << std::endl;
		return 1;
	}

	// ---------------------------------------------------------------- instance
	VkApplicationInfo app;
	memset(&app, 0, sizeof(app));
	app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
	app.pApplicationName = "poclmembench";
	app.applicationVersion = VK_MAKE_VERSION(2, 0, 0);
	app.pEngineName = "poclmembench";
	app.engineVersion = VK_MAKE_VERSION(2, 0, 0);
	app.apiVersion = VK_API_VERSION_1_0;
	VkInstanceCreateInfo ic;
	memset(&ic, 0, sizeof(ic));
	ic.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	ic.pApplicationInfo = &app;
	VulkanSession s;
	VkResult r = g_vk.vkCreateInstance(&ic, NULL, &s.instance);
	if (r != VK_SUCCESS) {
		out << "FAILED (vkCreateInstance, vk result " << r << ")" << std::endl;
		return 1;
	}

	uint32_t count = 0;
	g_vk.vkEnumeratePhysicalDevices(s.instance, &count, NULL);
	if (deviceIdx < 0 || (uint32_t) deviceIdx >= count) {
		out << "FAILED (Vulkan device " << deviceIdx << " not found)"
				<< std::endl;
		s.release();
		return 1;
	}
	std::vector<VkPhysicalDevice> devices(count);
	g_vk.vkEnumeratePhysicalDevices(s.instance, &count, devices.data());
	sortGpusFirst(devices);
	s.physical = devices[deviceIdx];

	VkPhysicalDeviceProperties props;
	memset(&props, 0, sizeof(props));
	g_vk.vkGetPhysicalDeviceProperties(s.physical, &props);
	VkPhysicalDeviceMemoryProperties memProps;
	memset(&memProps, 0, sizeof(memProps));
	g_vk.vkGetPhysicalDeviceMemoryProperties(s.physical, &memProps);
	const unsigned long long totalMem = deviceLocalBytes(memProps);

	// memory geometry for the VRAM diagnostics: the heaps are the
	// physical memory pools of the device and the types are the
	// property combinations chunk buffers can be bound with (the
	// "chunk memory" line below shows which type/heap actually got
	// used)
	{
		std::ostringstream heaps;
		heaps << "memory heaps:";
		for (uint32_t h = 0; h < memProps.memoryHeapCount; h++)
			heaps << " " << h << ": " << std::fixed << std::setprecision(2)
					<< (double) memProps.memoryHeaps[h].size
							/ (1024.0 * 1024.0 * 1024.0) << " GB"
					<< (memProps.memoryHeaps[h].flags
							& VK_MEMORY_HEAP_DEVICE_LOCAL_BIT
							? " (device-local)" : "");
		out << heaps.str() << std::endl;
		std::ostringstream types;
		types << "memory types:";
		for (uint32_t t = 0; t < memProps.memoryTypeCount; t++) {
			const VkMemoryPropertyFlags fl =
					memProps.memoryTypes[t].propertyFlags;
			types << " " << t << ": heap "
					<< memProps.memoryTypes[t].heapIndex << " ("
					<< (fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
							? "device-local" : "host")
					<< (fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
							? ", host-visible" : "")
					<< (fl & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
							? ", host-coherent" : "")
					<< (fl & VK_MEMORY_PROPERTY_HOST_CACHED_BIT
							? ", host-cached" : "")
					<< (fl & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT
							? ", lazily-allocated" : "")
					<< ")";
		}
		out << types.str() << std::endl;
	}
	/**
	 * Vulkan exposes the heap sizes but not how much of a heap the
	 * desktop or other processes already hold, so there is no "VRAM in
	 * use" figure to report and no free-memory figure to size the run
	 * from; the allocation stops on its own when vkAllocateMemory fails.
	 * Say so, so the missing figure reads as a platform limit: failing
	 * chunks are still clustered by their address ranges (or MB offsets).
	 */
	out << "VRAM: Vulkan reports heap sizes but no free-memory API; the"
			" allocation stops when the heap is exhausted" << std::endl;

	// VK_KHR_buffer_device_address: the GPU address of every chunk
	// buffer, so the VRAM diagnostics can cluster failing chunks by
	// their address space instead of by MB offsets. The probe result
	// is only the advertisement - the function is resolved from the
	// device below, and some drivers (software devices) advertise the
	// extension without dispatching it, so the final state decides.
	bool haveBufAddr = false;
	{
		uint32_t extCount = 0;
		g_vk.vkEnumerateDeviceExtensionProperties(s.physical, NULL,
				&extCount, NULL);
		if (extCount > 0) {
			std::vector<VkExtensionProperties> exts(extCount);
			if (g_vk.vkEnumerateDeviceExtensionProperties(s.physical, NULL,
					&extCount, exts.data()) == VK_SUCCESS) {
				for (uint32_t e = 0; e < extCount; e++)
					if (strcmp(exts[e].extensionName,
							VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)
							== 0)
						haveBufAddr = true;
			}
		}
	}

	// --------------------------------------------- queue family + logical device
	uint32_t familyCount = 0;
	g_vk.vkGetPhysicalDeviceQueueFamilyProperties(s.physical, &familyCount,
			NULL);
	std::vector<VkQueueFamilyProperties> families(familyCount);
	g_vk.vkGetPhysicalDeviceQueueFamilyProperties(s.physical, &familyCount,
			families.data());
	int family = -1;
	uint32_t timestampValidBits = 0;
	for (uint32_t i = 0; i < familyCount; i++) {
		if (families[i].queueCount > 0
				&& (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
				&& (families[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) {
			family = (int) i;
			timestampValidBits = families[i].timestampValidBits;
			break;
		}
	}
	if (family < 0) {
		out << "FAILED (no compute+transfer queue family on " << props.deviceName
				<< ")" << std::endl;
		s.release();
		return 1;
	}
	s.queueFamily = (uint32_t) family;
	{
		const char *typeStr =
				props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
				? "discrete GPU"
				: props.deviceType
					== VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
				? "integrated GPU"
				: props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU
				? "software (CPU) device"
				: props.deviceType
					== VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU
				? "virtual GPU"
				: "other";
		out << "device: " << props.deviceName << ", type: " << typeStr
				<< ", queue family " << family << " with "
				<< families[family].queueCount << " queue(s)" << std::endl;
		if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
			out << "WARNING: software Vulkan device (CPU fallback): expect "
					"low speeds and an idle GPU" << std::endl;
	}

	// ------------------------------------------------- chunk geometry
	// The chunk buffers are allocated lazily, right before each chunk
	// is benchmarked (see the chunk loop below), so the device memory
	// grows chunk by chunk with the progress instead of being committed
	// all at once up front.
	const unsigned long long chunkBytes =
			(unsigned long long) chunkMB * 1024ull * 1024ull;
	/**
	 * Budget over the device-local heap: Vulkan has no free-memory
	 * query, so the run reserves the common headroom (total/8, minimum
	 * 256 MB, see VramPolicy.hpp) for the desktop and the driver - the
	 * earlier plan claimed the whole heap and the WDDM driver evicted
	 * the chunks around instead. Whole chunks only: the
	 * (chunkBytes - 1) trick could plan one chunk more than fits.
	 */
	unsigned long long headroom = vramHeadroomBytes(totalMem);
	unsigned long long allocMem = totalMem > headroom ? totalMem - headroom : 0;
	unsigned long long partialPlan = 0;
	/** uneven last chunk: the shared plan formula (VramPolicy.hpp) turns
	 * the budget remainder into a smaller final chunk */
	unsigned long long chunkLimit =
			vramPlanChunks(allocMem, chunkBytes, &partialPlan);
	const unsigned long long fullSlots =
			partialPlan > 0 ? chunkLimit - 1 : chunkLimit;
	out << "VRAM: " << totalMem / (1024ull * 1024ull)
			<< " MB device-local heap, " << headroom / (1024ull * 1024ull)
			<< " MB headroom reserved (Vulkan reports no free memory), "
			<< "filling " << allocMem / (1024ull * 1024ull) << " MB"
			<< std::endl;
	if (maxChunks > 0 && (unsigned long long) maxChunks < chunkLimit)
		chunkLimit = (unsigned long long) maxChunks;
	/** the uneven final slot survived the maxChunks clamp? */
	const bool hasPartial = partialPlan > 0 && fullSlots < chunkLimit;
	const unsigned long long partialBufSize = hasPartial ? partialPlan : 0;
	if (hasPartial)
		out << "last chunk: " << partialBufSize / (1024.0 * 1024.0)
				<< " MB (budget remainder)" << std::endl;
	if (chunkLimit == 0) {
		/** the chunk does not fit into the fillable VRAM: fail with a
		 * clear line instead of reporting an empty run as OK */
		out << "Problem !!! chunk " << chunkMB << " MB does not fit into "
				<< "the fillable VRAM" << std::endl;
		s.release();
		return 1;
	}
	// parallel <= 1 keeps the sequential one-chunk-at-a-time behaviour,
	// parallel > 1 spreads the chunks over one worker per CPU core
	int workers = parallel <= 1 ? 1
			: (int) std::min<unsigned long long>(
					(unsigned long long) parallel, chunkLimit);
	if (workers < 1)
		workers = 1;
	/**
	 * Dispatches per submit: the repeats of one chunk are recorded into
	 * command buffers with this many dispatches each and submitted as
	 * groups - one host round trip per group instead of one per dispatch.
	 * Capped so a single submit never runs long enough to trip a driver
	 * watchdog on slow devices.
	 */
	const int vkBatch = repeats < 256 ? repeats : 256;

	/** four chunks per device memory slab: the chunk buffers are
	 * suballocated inside the slab, so vkAllocateMemory - milliseconds on
	 * Windows - runs once per four chunks instead of once per chunk */
	const size_t slabBytes = (size_t) chunkBytes * 4;

	// ask the family for as many queues as there are workers (capped by
	// what it exposes): with a multi queue family the parallel workers
	// submit on separate hardware queues, with a single queue family
	// they all share queue 0 (the submits are serialised then)
	uint32_t queueWant = (uint32_t) std::min<unsigned int>(
			(unsigned int) workers, families[(uint32_t) family].queueCount);

	float priority = 0;
	VkDeviceQueueCreateInfo qc;
	memset(&qc, 0, sizeof(qc));
	qc.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
	qc.queueFamilyIndex = s.queueFamily;
	qc.queueCount = queueWant;
	qc.pQueuePriorities = &priority;
	VkDeviceCreateInfo dc;
	memset(&dc, 0, sizeof(dc));
	dc.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	dc.queueCreateInfoCount = 1;
	dc.pQueueCreateInfos = &qc;
	/** enable VK_KHR_buffer_device_address when the device has it, so
	 * vkGetBufferDeviceAddress can be resolved below */
	const char *enabledExts[1] = {
			VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME };
	dc.enabledExtensionCount = haveBufAddr ? 1 : 0;
	dc.ppEnabledExtensionNames = haveBufAddr ? enabledExts : NULL;
	r = g_vk.vkCreateDevice(s.physical, &dc, NULL, &s.device);
	if (r != VK_SUCCESS) {
		out << "FAILED (vkCreateDevice, vk result " << r << ")" << std::endl;
		s.release();
		return 1;
	}
	bool bufAddrAdvertised = haveBufAddr;
	if (haveBufAddr) {
		g_vk.vkGetBufferDeviceAddress =
				(PFN_vkGetBufferDeviceAddress) g_vk.vkGetDeviceProcAddr(
						s.device, "vkGetBufferDeviceAddress");
		if (!g_vk.vkGetBufferDeviceAddress) {
			/** advertised but not dispatchable (seen on software
			 * devices): cluster by MB offsets instead */
			haveBufAddr = false;
		}
	}
	if (!haveBufAddr)
		out << "buffer device addresses: VK_KHR_buffer_device_address "
				<< (bufAddrAdvertised
						? "advertised but not dispatchable by this driver"
						: "not available on this device")
				<< ", the VRAM diagnostics cluster by MB offsets"
				<< std::endl;
	else
		out << "buffer device addresses: VK_KHR_buffer_device_address "
				"active, every chunk line carries its GPU address range"
				<< std::endl;
	std::vector<VkQueue> workerQueues(queueWant);
	for (uint32_t q = 0; q < queueWant; q++)
		g_vk.vkGetDeviceQueue(s.device, s.queueFamily, q, &workerQueues[q]);

	// ------------------------------------------------- kernel + pipeline objects
	VkShaderModuleCreateInfo sm;
	memset(&sm, 0, sizeof(sm));
	sm.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	sm.codeSize = VK_FILL_KERNEL_SPIRV_SIZE;
	sm.pCode = (const uint32_t *) VK_FILL_KERNEL_SPIRV;
	r = g_vk.vkCreateShaderModule(s.device, &sm, NULL, &s.shader);
	if (r != VK_SUCCESS) {
		out << "FAILED (vkCreateShaderModule, vk result " << r << ")"
				<< std::endl;
		s.release();
		return 1;
	}

	VkDescriptorSetLayoutBinding binding;
	memset(&binding, 0, sizeof(binding));
	binding.binding = 0;
	binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	binding.descriptorCount = 1;
	binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	VkDescriptorSetLayoutCreateInfo dsl;
	memset(&dsl, 0, sizeof(dsl));
	dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	dsl.bindingCount = 1;
	dsl.pBindings = &binding;
	r = g_vk.vkCreateDescriptorSetLayout(s.device, &dsl, NULL,
			&s.descriptorSetLayout);
	if (r != VK_SUCCESS) {
		out << "FAILED (vkCreateDescriptorSetLayout, vk result " << r << ")"
				<< std::endl;
		s.release();
		return 1;
	}

	VkPushConstantRange pcr;
	memset(&pcr, 0, sizeof(pcr));
	pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	pcr.offset = 0;
	pcr.size = sizeof(unsigned int);
	VkPipelineLayoutCreateInfo pl;
	memset(&pl, 0, sizeof(pl));
	pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	pl.setLayoutCount = 1;
	pl.pSetLayouts = &s.descriptorSetLayout;
	pl.pushConstantRangeCount = 1;
	pl.pPushConstantRanges = &pcr;
	r = g_vk.vkCreatePipelineLayout(s.device, &pl, NULL, &s.pipelineLayout);
	if (r != VK_SUCCESS) {
		out << "FAILED (vkCreatePipelineLayout, vk result " << r << ")"
				<< std::endl;
		s.release();
		return 1;
	}

	VkDescriptorPoolSize poolSize;
	memset(&poolSize, 0, sizeof(poolSize));
	poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	poolSize.descriptorCount = 1;
	VkDescriptorPoolCreateInfo dpc;
	memset(&dpc, 0, sizeof(dpc));
	dpc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	dpc.maxSets = (uint32_t) workers;
	dpc.poolSizeCount = 1;
	dpc.pPoolSizes = &poolSize;
	r = g_vk.vkCreateDescriptorPool(s.device, &dpc, NULL, &s.descriptorPool);
	if (r != VK_SUCCESS) {
		out << "FAILED (vkCreateDescriptorPool, vk result " << r << ")"
				<< std::endl;
		s.release();
		return 1;
	}

	std::vector<VkDescriptorSet> descriptorSets(workers);
	std::vector<VkDescriptorSetLayout> setLayouts(workers,
			s.descriptorSetLayout);
	VkDescriptorSetAllocateInfo dsai;
	memset(&dsai, 0, sizeof(dsai));
	dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	dsai.descriptorPool = s.descriptorPool;
	dsai.descriptorSetCount = (uint32_t) workers;
	dsai.pSetLayouts = setLayouts.data();
	r = g_vk.vkAllocateDescriptorSets(s.device, &dsai,
			descriptorSets.data());
	if (r != VK_SUCCESS) {
		out << "FAILED (vkAllocateDescriptorSets, vk result " << r << ")"
				<< std::endl;
		s.release();
		return 1;
	}

	VkPipelineShaderStageCreateInfo stage;
	memset(&stage, 0, sizeof(stage));
	stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	stage.module = s.shader;
	stage.pName = "main";
	VkComputePipelineCreateInfo cp;
	memset(&cp, 0, sizeof(cp));
	cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
	cp.stage = stage;
	cp.layout = s.pipelineLayout;
	r = g_vk.vkCreateComputePipelines(s.device, VK_NULL_HANDLE, 1, &cp, NULL,
			&s.pipeline);
	if (r != VK_SUCCESS) {
		out << "FAILED (vkCreateComputePipelines, vk result " << r
				<< ", the driver may not support SPIR-V compute shaders)"
				<< std::endl;
		s.release();
		return 1;
	}

	// ------------------------------------------------- command pool + fence
	VkCommandPoolCreateInfo cpc;
	memset(&cpc, 0, sizeof(cpc));
	cpc.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	cpc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	cpc.queueFamilyIndex = s.queueFamily;
	r = g_vk.vkCreateCommandPool(s.device, &cpc, NULL, &s.commandPool);
	if (r != VK_SUCCESS) {
		out << "FAILED (vkCreateCommandPool, vk result " << r << ")" << std::endl;
		s.release();
		return 1;
	}

	// timestamp queries when the queue family supports them
	if (timestampValidBits > 0) {
		VkQueryPoolCreateInfo qpc;
		memset(&qpc, 0, sizeof(qpc));
		qpc.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
		qpc.queryType = VK_QUERY_TYPE_TIMESTAMP;
		qpc.queryCount = 2u * (uint32_t) workers
				* (uint32_t) vkBatch;
		if (g_vk.vkCreateQueryPool(s.device, &qpc, NULL, &s.queryPool)
				!= VK_SUCCESS)
			s.queryPool = VK_NULL_HANDLE; /** fall back to the host clock */
	}

	// ------------------------------------------------- host visible staging
	{
		VkBufferCreateInfo bc;
		memset(&bc, 0, sizeof(bc));
		bc.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		bc.size = chunkBytes;
		bc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT
				| VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		bc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		r = g_vk.vkCreateBuffer(s.device, &bc, NULL, &s.staging);
		if (r == VK_SUCCESS) {
			VkMemoryRequirements req;
			memset(&req, 0, sizeof(req));
			g_vk.vkGetBufferMemoryRequirements(s.device, s.staging, &req);
			uint32_t typeIndex = (uint32_t) -1;
			for (uint32_t pass = 0; pass < 2 && typeIndex == (uint32_t) -1;
					pass++) {
				VkMemoryPropertyFlags want = pass == 0
						? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
								| VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
						: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
				for (uint32_t t = 0; t < 32 && typeIndex == (uint32_t) -1; t++) {
					if (!(req.memoryTypeBits & (1u << t)))
						continue;
					if ((memProps.memoryTypes[t].propertyFlags & want) == want)
						typeIndex = t;
				}
			}
			VkMemoryAllocateInfo mi;
			memset(&mi, 0, sizeof(mi));
			mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
			mi.allocationSize = req.size;
			mi.memoryTypeIndex = typeIndex;
			if (g_vk.vkAllocateMemory(s.device, &mi, NULL, &s.stagingMemory)
					!= VK_SUCCESS
					|| g_vk.vkBindBufferMemory(s.device, s.staging,
							s.stagingMemory, 0) != VK_SUCCESS) {
				out << "FAILED (staging buffer allocation)" << std::endl;
				s.release();
				return 1;
			}
		} else {
			out << "FAILED (staging buffer creation, vk result " << r << ")"
					<< std::endl;
			s.release();
			return 1;
		}
	}

	/**
	 * Small warmup dispatch before the chunk loop: on many drivers the
	 * first dispatch of a pipeline triggers the actual shader compilation
	 * (seconds on some), which would otherwise land on the first chunk's
	 * warmup dispatch and make the run look stuck right after "Running
	 * Bench test on". One workgroup-sized dispatch here pays that one
	 * time cost during setup instead. Every failure is ignored - the
	 * warmup only moves the cost earlier, the chunk loop warms up again
	 * anyway. Worker 0's descriptor set is re-pointed at its first chunk
	 * before any dispatch, so the warmup binding does not leak into the
	 * run.
	 */
	{
		VkBufferCreateInfo bc;
		memset(&bc, 0, sizeof(bc));
		bc.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		bc.size = (VkDeviceSize) BLOCK_SIZE * 16; /** one workgroup of uvec4 */
		bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
		bc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		VkBuffer warm = VK_NULL_HANDLE;
		VkDeviceMemory warmMem = VK_NULL_HANDLE;
		if (g_vk.vkCreateBuffer(s.device, &bc, NULL, &warm) == VK_SUCCESS) {
			VkMemoryRequirements req;
			memset(&req, 0, sizeof(req));
			g_vk.vkGetBufferMemoryRequirements(s.device, warm, &req);
			uint32_t typeIndex = (uint32_t) -1;
			for (uint32_t t = 0; t < 32 && typeIndex == (uint32_t) -1; t++)
				if (req.memoryTypeBits & (1u << t))
					typeIndex = t;
			if (typeIndex != (uint32_t) -1) {
				VkMemoryAllocateInfo mi;
				memset(&mi, 0, sizeof(mi));
				mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
				mi.allocationSize = req.size ? req.size : 1;
				mi.memoryTypeIndex = typeIndex;
				if (g_vk.vkAllocateMemory(s.device, &mi, NULL, &warmMem)
						== VK_SUCCESS
						&& g_vk.vkBindBufferMemory(s.device, warm, warmMem,
								0) == VK_SUCCESS) {
					VkDescriptorBufferInfo dbi;
					memset(&dbi, 0, sizeof(dbi));
					dbi.buffer = warm;
					dbi.offset = 0;
					dbi.range = VK_WHOLE_SIZE;
					VkWriteDescriptorSet wds;
					memset(&wds, 0, sizeof(wds));
					wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
					wds.dstSet = descriptorSets[0];
					wds.dstBinding = 0;
					wds.descriptorCount = 1;
					wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
					wds.pBufferInfo = &dbi;
					g_vk.vkUpdateDescriptorSets(s.device, 1, &wds, 0, NULL);
					VkCommandBuffer wb = VK_NULL_HANDLE;
					VkCommandBufferAllocateInfo cabi;
					memset(&cabi, 0, sizeof(cabi));
					cabi.sType =
							VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
					cabi.commandPool = s.commandPool;
					cabi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
					cabi.commandBufferCount = 1;
					VkCommandBufferBeginInfo bi;
					memset(&bi, 0, sizeof(bi));
					bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
					bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
					VkFence wf = VK_NULL_HANDLE;
					VkFenceCreateInfo fc;
					memset(&fc, 0, sizeof(fc));
					fc.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
					if (g_vk.vkCreateFence(s.device, &fc, NULL, &wf)
									== VK_SUCCESS
							&& g_vk.vkAllocateCommandBuffers(s.device, &cabi,
									&wb) == VK_SUCCESS
							&& g_vk.vkBeginCommandBuffer(wb, &bi)
									== VK_SUCCESS) {
						const unsigned int warmCount = BLOCK_SIZE;
						g_vk.vkCmdBindPipeline(wb,
								VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
						g_vk.vkCmdBindDescriptorSets(wb,
								VK_PIPELINE_BIND_POINT_COMPUTE,
								s.pipelineLayout, 0, 1, &descriptorSets[0],
								0, NULL);
						g_vk.vkCmdPushConstants(wb, s.pipelineLayout,
								VK_SHADER_STAGE_COMPUTE_BIT, 0,
								sizeof(unsigned int), &warmCount);
						g_vk.vkCmdDispatch(wb, 1, 1, 1);
						if (g_vk.vkEndCommandBuffer(wb) == VK_SUCCESS) {
							VkSubmitInfo si;
							memset(&si, 0, sizeof(si));
							si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
							si.commandBufferCount = 1;
							si.pCommandBuffers = &wb;
							if (g_vk.vkQueueSubmit(workerQueues[0], 1, &si,
									wf) == VK_SUCCESS) {
								if (g_vk.vkWaitForFences(s.device, 1, &wf,
										VK_TRUE,
										5000000000ull) != VK_SUCCESS)
									/** timed out: drain first so the
									 * destroy below does not race the
									 * GPU */
									g_vk.vkDeviceWaitIdle(s.device);
							}
						}
					}
					if (wf != VK_NULL_HANDLE)
						g_vk.vkDestroyFence(s.device, wf, NULL);
				}
			}
			g_vk.vkDestroyBuffer(s.device, warm, NULL);
		}
		if (warmMem != VK_NULL_HANDLE)
			g_vk.vkFreeMemory(s.device, warmMem, NULL);
	}

	const unsigned long long mSIZE = chunkBytes;
	const int mCOUNT = (int) (mSIZE / sizeof(unsigned int)); // number of int32 words
	const int vectorCount = (int) (mSIZE / 16);     // number of uvec4 vectors

	// host side reference content (every int32 word = 125, exactly what the
	// kernel writes) and expected CRC
	std::vector<unsigned int> reference((size_t) mCOUNT, FILL_VALUE);
	uint32_t expectedCrc = crc32::compute(reference.data(), (size_t) mSIZE);
	/** uneven last chunk: the expected CRC of the partial chunk is the
	 * CRC of the matching prefix of the fill pattern */
	const uint32_t partialCrc = hasPartial
			? crc32::compute(reference.data(), (size_t) partialBufSize) : 0;
	/** size of every chunk buffer (0 = not allocated yet): the uneven
	 * final chunk is smaller than a full one; the record lambda copies
	 * exactly this many bytes back */
	std::vector<size_t> bufSizes((size_t) chunkLimit, 0);

	out << "Running Bench test on:" << props.deviceName << std::endl;
	if (stress)
		out << "stress test: continuous fill+verify passes until stopped"
				<< std::endl;

	// dispatch width, capped by the device limit (the kernel is a grid stride
	// loop, so a capped dispatch still fills the whole chunk)
	uint32_t needed = (uint32_t) ((vectorCount + BLOCK_SIZE - 1) / BLOCK_SIZE);
	uint32_t workGroups = needed < props.limits.maxComputeWorkGroupCount[0]
			? needed : props.limits.maxComputeWorkGroupCount[0];
	if (workGroups == 0)
		workGroups = 1;

	/**
	 * Per worker GPU context: own command buffer, fence, descriptor set
	 * and timestamp queries; the queue is taken from workerQueues.
	 */
	struct WorkerCtx {
		VkQueue queue;
		VkCommandBuffer cb;
		VkFence fence;
		VkDescriptorSet set;
		uint32_t qBase; /** first timestamp query of this worker */
		size_t curBuf;  /** chunk the record lambda copies from */
		uint32_t curVecs; /** uvec4 count of the current chunk: the
		 *  uneven final chunk pushes its smaller count, the grid stride
		 *  kernel then fills exactly that many vectors */
	};

	/**
	 * Record one dispatch (+ optional timestamp queries + readback copy).
	 * The readback copy is only recorded when `copy` is set - once per
	 * chunk after the timed runs, like the OpenCL engine - so the timed
	 * passes measure the fill alone and the PCIe traffic stays at 1x.
	 */
	auto record = [&](WorkerCtx &w, bool timed, bool copy) -> VkResult {
		VkResult rr = g_vk.vkResetCommandBuffer(w.cb, 0);
		if (rr != VK_SUCCESS)
			return rr;
		VkCommandBufferBeginInfo bi;
		memset(&bi, 0, sizeof(bi));
		bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		rr = g_vk.vkBeginCommandBuffer(w.cb, &bi);
		if (rr != VK_SUCCESS)
			return rr;
		if (timed && s.queryPool != VK_NULL_HANDLE) {
			g_vk.vkCmdResetQueryPool(w.cb, s.queryPool, w.qBase, 2);
			g_vk.vkCmdWriteTimestamp(w.cb,
					VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.queryPool, w.qBase);
		}
		g_vk.vkCmdBindPipeline(w.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
				s.pipeline);
		g_vk.vkCmdBindDescriptorSets(w.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
				s.pipelineLayout, 0, 1, &w.set, 0, NULL);
		g_vk.vkCmdPushConstants(w.cb, s.pipelineLayout,
				VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(unsigned int),
				&w.curVecs);
		g_vk.vkCmdDispatch(w.cb, workGroups, 1, 1);
		if (timed && s.queryPool != VK_NULL_HANDLE)
			g_vk.vkCmdWriteTimestamp(w.cb,
					VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.queryPool,
					w.qBase + 1);
		if (copy) {
			/** the readback copy reads what the dispatch wrote: barrier */
			VkBufferMemoryBarrier barrier;
			memset(&barrier, 0, sizeof(barrier));
			barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
			barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
			barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
			barrier.srcQueueFamilyIndex = s.queueFamily;
			barrier.dstQueueFamilyIndex = s.queueFamily;
			barrier.buffer = s.buffers[w.curBuf];
			barrier.offset = 0;
			barrier.size = bufSizes[w.curBuf];
			g_vk.vkCmdPipelineBarrier(w.cb,
					VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1, &barrier,
					0, NULL);
			VkBufferCopy region;
			memset(&region, 0, sizeof(region));
			region.srcOffset = 0;
			region.dstOffset = 0;
			region.size = bufSizes[w.curBuf];
			g_vk.vkCmdCopyBuffer(w.cb, s.buffers[w.curBuf], s.staging, 1,
					&region);
		}
		return g_vk.vkEndCommandBuffer(w.cb);
	};

	/**
	 * Record a group of `count` fill dispatches into one command buffer,
	 * with a timestamp pair per dispatch. The commands of one command
	 * buffer execute in order on the queue, so every dispatch starts after
	 * the previous one finished and the timestamps measure honest
	 * per-dispatch times - no barriers between them needed (they would
	 * only drain the GPU once per dispatch). One submit per group instead
	 * of one per dispatch: on Windows a submit/fence round trip costs
	 * milliseconds, and hundreds of them per chunk dominated the gap
	 * between the chunk log lines.
	 */
	auto recordBatch = [&](WorkerCtx &w, int count) -> VkResult {
		VkResult rr = g_vk.vkResetCommandBuffer(w.cb, 0);
		if (rr != VK_SUCCESS)
			return rr;
		VkCommandBufferBeginInfo bi;
		memset(&bi, 0, sizeof(bi));
		bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		rr = g_vk.vkBeginCommandBuffer(w.cb, &bi);
		if (rr != VK_SUCCESS)
			return rr;
		const bool useTs = s.queryPool != VK_NULL_HANDLE;
		if (useTs)
			g_vk.vkCmdResetQueryPool(w.cb, s.queryPool, w.qBase,
					(uint32_t) (2 * count));
		g_vk.vkCmdBindPipeline(w.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
				s.pipeline);
		g_vk.vkCmdBindDescriptorSets(w.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
				s.pipelineLayout, 0, 1, &w.set, 0, NULL);
		g_vk.vkCmdPushConstants(w.cb, s.pipelineLayout,
				VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(unsigned int),
				&w.curVecs);
		for (int i = 0; i < count; i++) {
			if (useTs)
				g_vk.vkCmdWriteTimestamp(w.cb,
						VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.queryPool,
						w.qBase + 2u * (uint32_t) i);
			g_vk.vkCmdDispatch(w.cb, workGroups, 1, 1);
			if (useTs)
				g_vk.vkCmdWriteTimestamp(w.cb,
						VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.queryPool,
						w.qBase + 2u * (uint32_t) i + 1u);
		}
		return g_vk.vkEndCommandBuffer(w.cb);
	};

	/**
	 * Submit the recorded command buffer and wait for it. The submit
	 * itself is serialised (Vulkan requires external synchronisation of
	 * queues); with a multi queue family the workers submit on separate
	 * queues, so the GPU work still overlaps.
	 */
	std::mutex submitMutex;
	auto submitAndWait = [&](WorkerCtx &w) -> VkResult {
		g_vk.vkResetFences(s.device, 1, &w.fence);
		VkSubmitInfo si;
		memset(&si, 0, sizeof(si));
		si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		si.commandBufferCount = 1;
		si.pCommandBuffers = &w.cb;
		VkResult rr;
		{
			std::lock_guard<std::mutex> lk(submitMutex);
			rr = g_vk.vkQueueSubmit(w.queue, 1, &si, w.fence);
		}
		if (rr != VK_SUCCESS)
			return rr;
		return g_vk.vkWaitForFences(s.device, 1, &w.fence, VK_TRUE,
				~0ull); /** wait forever */
	};

	// parallel <= 1 keeps the sequential one-chunk-at-a-time behaviour,
	// parallel > 1 spreads the chunks over one worker per CPU core
	if (workers > 1)
		out << "Parallel chunk mode: " << workers
				<< " workers (one chunk per CPU core)" << std::endl;
	std::atomic<bool> stopped(false);
	std::atomic<size_t> failedChunks(0);
	std::atomic<size_t> chunksDone(0);
	std::atomic<size_t> allocatedChunks(0);
	/** shared chunk counter: parallel workers pull the next chunk from
	 * it instead of owning a fixed contiguous range, so the load stays
	 * balanced down to the very last chunk */
	std::atomic<size_t> nextChunk(0);
	/** best chunk speed of this run and the slow-chunk diagnostic budget:
	 * a chunk running at a quarter of the best speed so far gets one
	 * diagnostic line with the free-memory figures and its wall time,
	 * three per run at most */
	std::atomic<double> bestSpeed(0);
	std::atomic<int> slowLogged(0);
	std::mutex outMutex;
	std::mutex readbackMutex; /** serialises the shared staging readback */
	std::mutex slabMutex; /** serialises the slab suballocation */
	bool slabLogged = false; /** chunk memory type logged once */
	std::atomic<bool> timingWarned(false); /** timestamp disagreement */
	/** allocation problems are only reported once, the stress test retries
	 * the missing chunks on every pass and must not flood the log */
	std::atomic<bool> allocWarned(false);
	/** address ranges of the failing chunks, clustered at the end */
	std::vector<failcluster::Range> failRanges;
	const size_t chunkCount = (size_t) chunkLimit;
	// one slot per chunk up front: every worker fills its own slots, so
	// the vector never reallocates while the workers run
	s.buffers.assign(chunkCount, VK_NULL_HANDLE);
	s.bufAddrs.assign(chunkCount, 0);

	auto runWorker = [&](int t) {
		WorkerCtx w;
		w.queue = workerQueues[t % workerQueues.size()];
		w.set = descriptorSets[t];
		w.qBase = 2u * (uint32_t) t * (uint32_t) vkBatch;
		w.curBuf = 0;
		VkCommandBufferAllocateInfo cabi;
		memset(&cabi, 0, sizeof(cabi));
		cabi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		cabi.commandPool = s.commandPool;
		cabi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		cabi.commandBufferCount = 1;
		if (g_vk.vkAllocateCommandBuffers(s.device, &cabi, &w.cb)
				!= VK_SUCCESS) {
			failedChunks++;
			std::lock_guard<std::mutex> lk(outMutex);
			out << "FAILED (command buffer allocation)" << std::endl;
			return;
		}
		VkFenceCreateInfo fc;
		memset(&fc, 0, sizeof(fc));
		fc.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
		if (g_vk.vkCreateFence(s.device, &fc, NULL, &w.fence) != VK_SUCCESS) {
			failedChunks++;
			std::lock_guard<std::mutex> lk(outMutex);
			out << "FAILED (fence creation)" << std::endl;
			return;
		}
		/** pull chunks from the shared counter until they run out: a
		 * worker that draws slow chunks cannot slow the others down, and
		 * no worker is left with a long tail alone (the old contiguous
		 * range split made 3+ workers crawl over the last chunks) */
		while (!stopped.load()) {
			const size_t b = nextChunk.fetch_add(1);
			if (b >= chunkCount)
				break;
			const int nr = (int) b;
			const int memStart = (int) (b * (unsigned long long) chunkMB);
			/** per-chunk size: the last chunk is the smaller one when the
			 * budget remainder was allocated as an uneven final chunk */
			const size_t csz = (hasPartial && b + 1 == chunkCount)
					? partialBufSize : chunkBytes;
			const size_t cwords = csz / 4;
			const size_t cszMB = csz >> 20;
			const uint32_t chunkExpectedCrc =
					(csz != chunkBytes) ? partialCrc : expectedCrc;
			w.curVecs = (uint32_t) (csz / 16);
			bufSizes[b] = csz;
			/** wall time of the whole chunk window (fill + readback +
			 * CRC): the slow-chunk diagnostic separates GPU time from
			 * host time */
			const std::chrono::steady_clock::time_point chunkStart =
					std::chrono::steady_clock::now();
			if (observer) {
				ChunkResult started;
				started.index = nr;
				started.startMB = memStart;
				started.endMB = memStart + cszMB;
				started.phase = CHUNK_STARTED;
				if (!observer(started)) { /** Stop button was pressed */
					stopped = true;
					break;
				}
			}
			// allocate this chunk now, so the device memory grows chunk by
			// chunk with the benchmark progress. The buffer is suballocated
			// inside a slab of device memory (four chunks per slab): a
			// vkAllocateMemory of 128 MB costs milliseconds on Windows,
			// and doing it for every single chunk was the pause before
			// each chunk's log line in the lazy chunking mode.
			VkBufferCreateInfo bc;
			memset(&bc, 0, sizeof(bc));
			bc.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
			bc.size = (VkDeviceSize) csz;
			bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
					| VK_BUFFER_USAGE_TRANSFER_DST_BIT
					| VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
			bc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
			/** stress passes after the first re-use the cached buffer: no
			 * new allocation and no slab binding for it */
			const bool fresh = s.buffers[b] == VK_NULL_HANDLE;
			VkBuffer buffer = s.buffers[b];
			VkResult aerr = VK_SUCCESS;
			if (fresh)
				aerr = g_vk.vkCreateBuffer(s.device, &bc, NULL, &buffer);
			if (aerr == VK_SUCCESS && fresh) {
				VkMemoryRequirements req;
				memset(&req, 0, sizeof(req));
				g_vk.vkGetBufferMemoryRequirements(s.device, buffer, &req);
				/** prefer a device local (VRAM) memory type */
				uint32_t typeIndex = (uint32_t) -1;
				for (uint32_t t = 0; t < 32 && typeIndex == (uint32_t) -1; t++) {
					if (!(req.memoryTypeBits & (1u << t)))
						continue;
					if (memProps.memoryTypes[t].propertyFlags
							& VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
						typeIndex = t;
				}
				if (typeIndex == (uint32_t) -1) /** nothing device local, take any */
					for (uint32_t t = 0; t < 32 && typeIndex == (uint32_t) -1; t++)
						if (req.memoryTypeBits & (1u << t))
							typeIndex = t;
				/** bind into the current slab; start a new one when the
				 * slab is full (the allocation is serialised across the
				 * parallel workers) */
				std::lock_guard<std::mutex> slabLk(slabMutex);
				/** log the memory type of the chunk buffers once: VRAM
				 * speed needs a device local type - if a fill runs at
				 * PCIe speed this line shows why */
				if (!slabLogged) {
					slabLogged = true;
					const VkMemoryPropertyFlags fl =
							memProps.memoryTypes[typeIndex].propertyFlags;
					const uint32_t heap =
							memProps.memoryTypes[typeIndex].heapIndex;
					std::lock_guard<std::mutex> outLk(outMutex);
					out << "chunk memory: type " << typeIndex << " ("
							<< (fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
										? "device-local"
										: "SYSTEM memory, NOT device local!")
							<< (fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
										? ", host-visible" : "")
							<< (fl & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
										? ", host-coherent" : "")
							<< "), heap " << heap << " ("
							<< memProps.memoryHeaps[heap].size
									/ (1024.0 * 1024.0) << " MB)"
							<< std::endl;
				}
				const size_t align = req.alignment ? req.alignment : 1;
				const size_t off = (s.slabUsed + align - 1) / align * align;
				/** four chunks per new slab, but never more than the plan
				 * still needs: a fixed 4x slab overshot the budget by up
				 * to three chunks on large chunk sizes (the headroom
				 * could not cover the overshoot and the driver evicted
				 * the chunks around instead) */
				size_t slabWant = slabBytes;
				const size_t chunksLeft = chunkLimit > allocatedChunks.load()
						? (size_t) (chunkLimit - allocatedChunks.load()) : 1;
				/** the bytes the plan still needs: every remaining slot a
				 * full chunk, the uneven final slot its smaller size */
				const unsigned long long bytesLeft =
						(unsigned long long) (chunksLeft - 1) * chunkBytes
						+ (hasPartial ? partialBufSize : chunkBytes);
				if (bytesLeft < slabWant)
					slabWant = (size_t) bytesLeft;
				if (req.size > slabWant)
					slabWant = req.size;
				if (s.slabMem != VK_NULL_HANDLE
						&& off + req.size <= s.slabSize) {
					aerr = g_vk.vkBindBufferMemory(s.device, buffer,
							s.slabMem, off);
					if (aerr == VK_SUCCESS)
						s.slabUsed = off + req.size;
				} else {
					VkMemoryAllocateInfo mi;
					memset(&mi, 0, sizeof(mi));
					mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
					mi.allocationSize = slabWant;
					mi.memoryTypeIndex = typeIndex;
					VkDeviceMemory slab = VK_NULL_HANDLE;
					aerr = g_vk.vkAllocateMemory(s.device, &mi, NULL, &slab);
					if (aerr == VK_SUCCESS) {
						s.slabs.push_back(slab);
						s.slabMem = slab;
						s.slabSize = slabWant;
						s.slabUsed = req.size;
						aerr = g_vk.vkBindBufferMemory(s.device, buffer,
								slab, 0);
					}
				}
			}
			if (aerr != VK_SUCCESS) {
				/** device memory used up (or the allocation failed): report
				 * this chunk as failed and stop, like the allocation loops of
				 * the other backends. Only the first failure reaches the
				 * log, the stress test retries on every pass. */
				if (!allocWarned.exchange(true)) {
					std::lock_guard<std::mutex> lk(outMutex);
					out << "Problem !!! allocation failed after "
							<< allocatedChunks.load() << " chunk(s)" << std::endl;
				}
				if (buffer != VK_NULL_HANDLE)
					g_vk.vkDestroyBuffer(s.device, buffer, NULL);
				if (observer) {
					ChunkResult done;
					done.phase = CHUNK_DONE;
					done.index = nr;
					done.startMB = memStart;
					done.endMB = memStart + cszMB;
					done.ok = false;
					done.error = "allocation failed";
					observer(done);
				}
				failedChunks++;
				break;
			}
			if (fresh) {
				s.buffers[b] = buffer;
				allocatedChunks++;
				/** GPU address of the fresh buffer, for the VRAM
				 * diagnostics (0 = unavailable) */
				if (g_vk.vkGetBufferDeviceAddress) {
					VkBufferDeviceAddressInfo bai;
					memset(&bai, 0, sizeof(bai));
					bai.sType =
							VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
					bai.buffer = buffer;
					const uint64_t addr = g_vk
							.vkGetBufferDeviceAddress(s.device, &bai);
					if (addr != 0)
						s.bufAddrs[b] = addr;
				}
			}
			w.curBuf = b;

			// point the descriptor set at this chunk
			VkDescriptorBufferInfo dbi;
			memset(&dbi, 0, sizeof(dbi));
			dbi.buffer = s.buffers[b];
			dbi.offset = 0;
			dbi.range = csz;
			VkWriteDescriptorSet wds;
			memset(&wds, 0, sizeof(wds));
			wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			wds.dstSet = w.set;
			wds.dstBinding = 0;
			wds.descriptorCount = 1;
			wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			wds.pBufferInfo = &dbi;
			g_vk.vkUpdateDescriptorSets(s.device, 1, &wds, 0, NULL);

			VkResult err;
			bool timingOk = true;
			double totalMs = 0;
			double hostMsTotal = 0;
			bool timingDiverged = false;
			if (stress) {
				// stress mode: one untimed fill dispatch per chunk per
				// pass; the readback copy below is submitted after it on
				// the same queue, so the ordering holds without
				// timestamps or warmup
				err = record(w, false, false);
				if (err == VK_SUCCESS)
					err = submitAndWait(w);
				timingOk = (err == VK_SUCCESS);
			} else {
				// warmup
				err = record(w, false, false);
				if (err == VK_SUCCESS)
					err = submitAndWait(w);
				timingOk = (err == VK_SUCCESS);
			}

			// timed runs (fill only, no readback copy in the timed
			// passes): the dispatches go into groups of vkBatch with one
			// submit per group, so a chunk costs repeats/vkBatch host
			// round trips instead of one per dispatch. The host clock
			// brackets every submit as a cross check of the GPU
			// timestamps: when the two disagree by more than 2x, the
			// chunk line carries the host clock value as well (the
			// timestamp period is driver reported and can be wrong)
			for (int done = 0; !stress && done < repeats && timingOk;) {
				const int count = repeats - done < vkBatch
						? repeats - done : vkBatch;
				err = recordBatch(w, count);
				if (err != VK_SUCCESS) {
					timingOk = false;
					break;
				}
				auto t0 = std::chrono::steady_clock::now();
				err = submitAndWait(w);
				auto t1 = std::chrono::steady_clock::now();
				if (err != VK_SUCCESS) {
					timingOk = false;
					break;
				}
				const double hostMs = std::chrono::duration<double,
						std::milli> (t1 - t0).count();
				hostMsTotal += hostMs;
				if (s.queryPool != VK_NULL_HANDLE) {
					std::vector<uint64_t> ts((size_t) 2 * (size_t) count);
					err = g_vk.vkGetQueryPoolResults(s.device, s.queryPool,
							w.qBase, (uint32_t) (2 * count),
							ts.size() * sizeof(uint64_t), ts.data(),
							sizeof(ts[0]), VK_QUERY_RESULT_64_BIT);
					if (err != VK_SUCCESS) {
						timingOk = false;
						break;
					}
					double gpuMs = 0;
					for (int i = 0; i < count; i++)
						gpuMs += (double) (ts[2 * (size_t) i + 1]
								- ts[2 * (size_t) i])
								* (double) props.limits.timestampPeriod / 1e6;
					totalMs += gpuMs;
					if (hostMs > 0 && gpuMs > 0
							&& (gpuMs > 2.0 * hostMs || hostMs > 2.0 * gpuMs))
						timingDiverged = true;
				} else {
					totalMs += hostMs; /** no timestamps: the host clock is
										 * the measurement */
				}
				done += count;
			}

			// one readback copy per chunk (not per repeat), like the OpenCL
			// engine, then read the staged chunk back to the host
			bool readOk = false;
			uint32_t crc = 0;
			size_t artifacts = 0;
			size_t firstBadWord = 0;
			if (timingOk) {
				/** shared staging buffer: the whole readback (copy, wait, map,
				 * check) is serialised across the workers */
				std::lock_guard<std::mutex> rbLk(readbackMutex);
				err = record(w, false, true);
				if (err == VK_SUCCESS)
					err = submitAndWait(w);
				if (err == VK_SUCCESS) {
					void *mapped = NULL;
					err = g_vk.vkMapMemory(s.device, s.stagingMemory, 0,
							(VkDeviceSize) csz, 0, &mapped);
					readOk = (err == VK_SUCCESS && mapped != NULL);
					if (readOk) {
						crc = crc32::compute(mapped, csz);
						if (crc != chunkExpectedCrc) {
							/** the content is wrong: scan for the bad
							 * words so the log can report how many and
							 * where. On a matching CRC the scan would
							 * only re-read the whole (possibly
							 * write-combined) staging memory for a
							 * 2^-32 event. */
							const unsigned int *words =
									(const unsigned int *) mapped;
							for (size_t word = 0; word < cwords; word++) {
								if (words[word] != FILL_VALUE) {
									if (artifacts == 0)
										firstBadWord = word;
									artifacts++;
								}
							}
						}
						g_vk.vkUnmapMemory(s.device, s.stagingMemory);
					}
				}
			}

			double avgMs = totalMs / repeats;
			bool ok = timingOk && readOk && artifacts == 0
					&& crc == chunkExpectedCrc;
			const double speedGbs =
					(timingOk && avgMs > 0)
							? csz / (double) avgMs / pow(2, 20) : 0;
			/** per chunk memory figure for the log line: the free host
			 * RAM (Vulkan has no free-VRAM query, the heap budget line at
			 * the start of the run carries the VRAM side). An
			 * over-allocating run shows up as a shrinking free-RAM
			 * column; the slow tail as a low speed next to plenty of
			 * free memory */
			const unsigned long long ramAvail = hostAvailBytes();
			const double prevBest = bestSpeed.load();
			if (speedGbs > prevBest)
				bestSpeed.store(speedGbs);
			const bool slowDiag = speedGbs > 0 && prevBest > 0
					&& speedGbs * 4 < prevBest
					&& slowLogged.fetch_add(1) < 3;

			if (timingDiverged && !timingWarned.exchange(true)) {
				std::lock_guard<std::mutex> lk(outMutex);
				out << "WARNING: the GPU timestamps disagree with the host"
						" clock by more than 2x on this device (reported"
						" timestamp period: " << props.limits.timestampPeriod
						<< ") - the chunk lines carry the host clock value"
						" as well" << std::endl;
			}

			// stress mode stays quiet on passing chunks: only failures and
			// the per pass summary reach the log
			if (!stress || !ok) {
				std::lock_guard<std::mutex> lk(outMutex);
				out << "Chunk: " << std::setw(3) << nr << " (" << std::setw(4)
						<< memStart << "-" << std::setw(4)
						<< (memStart + cszMB) << ")MB";
				out << " Speed: ";
				if (speedGbs > 0)
					out << std::fixed << std::setprecision(2) << speedGbs
							<< " GByte/s ";
				else
					out << "n/a ";
				if (timingOk && timingDiverged && hostMsTotal > 0)
					out << "(host clock: " << std::fixed << std::setprecision(2)
							<< (double) csz * (double) repeats / hostMsTotal
									/ pow(2, 20) << " GByte/s) ";
				out << "crc:" << toHex(crc) << " ";
				/** the GPU address range of this chunk when the buffer
				 * device address extension is available */
				if (s.bufAddrs[b] != 0)
					out << "addr:0x" << std::hex << s.bufAddrs[b] << "-0x"
							<< (s.bufAddrs[b] + csz) << std::dec
							<< " ";
				if (!timingOk)
					out << "error:vk result " << err << " ";
				else if (!readOk)
					out << "error:readback failed ";
				if (artifacts > 0)
					out << "artifacts:" << artifacts << "(first@"
							<< firstBadWord << ") ";
				if (readOk && crc != chunkExpectedCrc)
					out << "crc_mismatch(expected:" << toHex(chunkExpectedCrc)
							<< ") ";
				out << (ok ? "OK" : "FAILED");
				out << " [free ram:" << ramAvail / (1024ull * 1024ull)
						<< " MB]";
				out << std::endl;
			}

			/** slow-chunk diagnostic: a chunk at a quarter of the best
			 * speed gets one line with the memory figures and the split
			 * between GPU fill time and the whole chunk window */
			if (slowDiag) {
				const unsigned long long wallMs =
						(unsigned long long) std::chrono::duration_cast
								<std::chrono::milliseconds>(
										std::chrono::steady_clock::now()
												- chunkStart).count();
				std::lock_guard<std::mutex> lk(outMutex);
				out << "SLOW CHUNK " << nr << ": " << std::fixed
						<< std::setprecision(2) << speedGbs
						<< " GByte/s, best so far " << prevBest
						<< " - fill " << avgMs << " ms of " << wallMs
						<< " ms wall, free ram "
						<< ramAvail / (1024ull * 1024ull) << " MB, "
						<< chunksDone.load() + 1 << " chunk(s) done so far"
						<< std::endl;
			}

			if (!ok) {
				failedChunks++;
				/** collect the failing range: the GPU address when the
				 * buffer device address extension is available, else
				 * the MB offsets */
				std::lock_guard<std::mutex> lk(outMutex);
				if (g_vk.vkGetBufferDeviceAddress && s.bufAddrs[b] != 0)
					failRanges.push_back(failcluster::Range(
							(unsigned long long) s.bufAddrs[b],
							(unsigned long long) (s.bufAddrs[b]
									+ csz)));
				else if (!g_vk.vkGetBufferDeviceAddress)
					failRanges.push_back(failcluster::Range(
							(unsigned long long) memStart,
							(unsigned long long) (memStart + cszMB)));
			}

			if (observer) {
				ChunkResult done;
				done.phase = CHUNK_DONE;
				done.index = nr;
				done.startMB = memStart;
				done.endMB = memStart + cszMB;
				done.speedGbs = speedGbs;
				done.ok = ok;
				done.crc = crc;
				done.expectedCrc = chunkExpectedCrc;
				done.artifacts = artifacts;
				done.firstBadWord = firstBadWord;
				if (!timingOk)
					done.error = "vk result " + std::to_string(err);
				else if (!readOk)
					done.error = "vkMapMemory failed";
				observer(done);
			}
			chunksDone++;
		}
		g_vk.vkDestroyFence(s.device, w.fence, NULL);
	};

	if (stress) {
		// stress mode: the whole chunk sweep cycles until the observer
		// requests a stop, the continuous load a memory stresser applies.
		// Chunk buffers allocated in the first pass are cached in
		// s.buffers and re-used by the later passes.
		size_t pass = 0;
		do {
			pass++;
			nextChunk = 0; /** every pass sweeps all chunks again */
			if (workers <= 1) {
				runWorker(0);
			} else {
				std::vector<std::thread> threads;
				for (int t = 0; t < workers; t++)
					threads.push_back(std::thread(runWorker, t));
				for (size_t t = 0; t < threads.size(); t++)
					threads[t].join();
			}
			if (!stopped.load()) {
				std::lock_guard<std::mutex> lk(outMutex);
				out << "Stress pass " << pass << ": " << chunksDone.load()
						<< " chunk(s) verified, " << failedChunks.load()
						<< " error(s)" << std::endl;
			}
		} while (!stopped.load());
	} else if (workers <= 1) {
		runWorker(0);
	} else {
		std::vector<std::thread> threads;
		for (int t = 0; t < workers; t++)
			threads.push_back(std::thread(runWorker, t));
		for (size_t t = 0; t < threads.size(); t++)
			threads[t].join();
	}

	/** the real byte total: the uneven final chunk is smaller than a full
	 * one, so the size sum replaces the count times chunkBytes */
	unsigned long long allocBytes = 0;
	for (size_t i = 0; i < bufSizes.size(); i++)
		allocBytes += bufSizes[i];
	out << "allocated " << allocBytes << " bytes "
			<< std::fixed << std::setprecision(2)
			<< (double) allocBytes / (1024.0 * 1024.0 * 1024.0)
			<< " GB" << std::endl;

	// VRAM diagnostics: cluster the failing chunks by address (or by MB
	// offsets when the device has no buffer device addresses)
	if (failedChunks.load() > 0 && !failRanges.empty()) {
		std::lock_guard<std::mutex> lk(outMutex);
		if (g_vk.vkGetBufferDeviceAddress)
			failcluster::report(out, failcluster::merge(failRanges), "",
					true);
		else
			failcluster::report(out, failcluster::merge(failRanges), "MB",
					false);
	}

	s.release();

	if (stopped) {
		if (stress)
			out << "STOPPED (user requested stop): " << chunksDone.load()
					<< " chunk(s) verified, " << failedChunks.load()
					<< " error(s)" << std::endl;
		else
			out << "STOPPED (user requested stop) after "
					<< chunksDone.load() << " chunk(s)" << std::endl;
		/** a stress run that found errors stays FAILED even when stopped */
		return stress && failedChunks.load() > 0 ? 1 : 2;
	}

	if (failedChunks == 0) {
		out << "RESULT: OK (" << allocatedChunks.load() << " chunks verified, crc:"
				<< toHex(expectedCrc);
		/** the uneven final chunk verifies against the CRC of its own
		 * prefix, not the full chunk CRC */
		if (hasPartial)
			out << ", last chunk " << partialBufSize / (1024.0 * 1024.0)
					<< " MB crc:" << toHex(partialCrc);
		out << ")" << std::endl;
		return 0;
	}
	out << "RESULT: FAILED (" << failedChunks.load() << "/" << allocatedChunks.load()
			<< " chunks with crc/error/artifact problems)" << std::endl;
	return 1;
}

}