"""ctypes declarations for the Vulkan 1.1 compute commands used by recr."""

from __future__ import annotations

import ctypes as ct
from ctypes import POINTER, c_char_p, c_float, c_int32, c_size_t, c_uint32, c_uint64, c_void_p
import sys

from gpu.backend import BackendError

# Vulkan dispatchable handles are pointers. Non-dispatchable handles are
# 64 bits even on hosts with 32-bit pointers.
Handle = c_uint64
Device = c_void_p
U32 = c_uint32
P = c_void_p
COMPUTE = 0x20  # VK_SHADER_STAGE_COMPUTE_BIT
STORAGE_BUFFER = 7
COMPUTE_BIND_POINT = 1
HOST_VISIBLE = 2
HOST_COHERENT = 4
HOST_CACHED = 8
QUEUE_COMPUTE = 2


class ApplicationInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("pApplicationName", c_char_p), ("applicationVersion", U32),
        ("pEngineName", c_char_p), ("engineVersion", U32), ("apiVersion", U32),
    ]


class InstanceCreateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("flags", U32), ("pApplicationInfo", POINTER(ApplicationInfo)),
        ("enabledLayerCount", U32), ("ppEnabledLayerNames", P),
        ("enabledExtensionCount", U32), ("ppEnabledExtensionNames", P),
    ]


class PhysicalDeviceLimits(ct.Structure):
    # The prefix through maxStorageBufferRange is all we read. Reserve the
    # remaining space (and VkDeviceSize alignment) for limits and sparse properties.
    _fields_ = [
        ("maxImageDimension1D", U32), ("maxImageDimension2D", U32), ("maxImageDimension3D", U32),
        ("maxImageDimensionCube", U32), ("maxImageArrayLayers", U32), ("maxTexelBufferElements", U32),
        ("maxUniformBufferRange", U32), ("maxStorageBufferRange", U32), ("unused", c_uint64 * 128),
    ]


class PhysicalDeviceProperties(ct.Structure):
    _fields_ = [
        ("apiVersion", U32), ("driverVersion", U32), ("vendorID", U32), ("deviceID", U32),
        ("deviceType", U32), ("deviceName", ct.c_char * 256), ("pipelineCacheUUID", ct.c_byte * 16),
        ("limits", PhysicalDeviceLimits),
    ]


class QueueFamilyProperties(ct.Structure):
    _fields_ = [
        ("queueFlags", U32), ("queueCount", U32), ("timestampValidBits", U32),
        ("minImageTransferGranularity", U32 * 3),
    ]


class MemoryType(ct.Structure):
    _fields_ = [("propertyFlags", U32), ("heapIndex", U32)]


class MemoryHeap(ct.Structure):
    _fields_ = [("size", c_uint64), ("flags", U32)]


class PhysicalDeviceMemoryProperties(ct.Structure):
    _fields_ = [
        ("memoryTypeCount", U32), ("memoryTypes", MemoryType * 32),
        ("memoryHeapCount", U32), ("memoryHeaps", MemoryHeap * 16),
    ]


class DeviceQueueCreateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("flags", U32), ("queueFamilyIndex", U32),
        ("queueCount", U32), ("pQueuePriorities", POINTER(c_float)),
    ]


class DeviceCreateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("flags", U32), ("queueCreateInfoCount", U32),
        ("pQueueCreateInfos", POINTER(DeviceQueueCreateInfo)), ("enabledLayerCount", U32),
        ("ppEnabledLayerNames", P), ("enabledExtensionCount", U32),
        ("ppEnabledExtensionNames", P), ("pEnabledFeatures", P),
    ]


class BufferCreateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("flags", U32), ("size", c_uint64), ("usage", U32),
        ("sharingMode", U32), ("queueFamilyIndexCount", U32), ("pQueueFamilyIndices", P),
    ]


class MemoryRequirements(ct.Structure):
    _fields_ = [("size", c_uint64), ("alignment", c_uint64), ("memoryTypeBits", U32)]


class MemoryAllocateInfo(ct.Structure):
    _fields_ = [("sType", U32), ("pNext", P), ("allocationSize", c_uint64), ("memoryTypeIndex", U32)]


class DescriptorSetLayoutBinding(ct.Structure):
    _fields_ = [
        ("binding", U32), ("descriptorType", U32), ("descriptorCount", U32),
        ("stageFlags", U32), ("pImmutableSamplers", P),
    ]


class DescriptorSetLayoutCreateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("flags", U32), ("bindingCount", U32),
        ("pBindings", POINTER(DescriptorSetLayoutBinding)),
    ]


class DescriptorPoolSize(ct.Structure):
    _fields_ = [("type", U32), ("descriptorCount", U32)]


class DescriptorPoolCreateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("flags", U32), ("maxSets", U32),
        ("poolSizeCount", U32), ("pPoolSizes", POINTER(DescriptorPoolSize)),
    ]


class DescriptorSetAllocateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("descriptorPool", Handle),
        ("descriptorSetCount", U32), ("pSetLayouts", POINTER(Handle)),
    ]


class DescriptorBufferInfo(ct.Structure):
    _fields_ = [("buffer", Handle), ("offset", c_uint64), ("range", c_uint64)]


class WriteDescriptorSet(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("dstSet", Handle), ("dstBinding", U32),
        ("dstArrayElement", U32), ("descriptorCount", U32), ("descriptorType", U32),
        ("pImageInfo", P), ("pBufferInfo", POINTER(DescriptorBufferInfo)), ("pTexelBufferView", P),
    ]


class PushConstantRange(ct.Structure):
    _fields_ = [("stageFlags", U32), ("offset", U32), ("size", U32)]


class PipelineLayoutCreateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("flags", U32), ("setLayoutCount", U32),
        ("pSetLayouts", POINTER(Handle)), ("pushConstantRangeCount", U32),
        ("pPushConstantRanges", POINTER(PushConstantRange)),
    ]


class ShaderModuleCreateInfo(ct.Structure):
    _fields_ = [("sType", U32), ("pNext", P), ("flags", U32), ("codeSize", c_size_t), ("pCode", P)]


class PipelineShaderStageCreateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("flags", U32), ("stage", U32),
        ("module", Handle), ("pName", c_char_p), ("pSpecializationInfo", P),
    ]


class ComputePipelineCreateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("flags", U32), ("stage", PipelineShaderStageCreateInfo),
        ("layout", Handle), ("basePipelineHandle", Handle), ("basePipelineIndex", c_int32),
    ]


class CommandPoolCreateInfo(ct.Structure):
    _fields_ = [("sType", U32), ("pNext", P), ("flags", U32), ("queueFamilyIndex", U32)]


class CommandBufferAllocateInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("commandPool", Handle),
        ("level", U32), ("commandBufferCount", U32),
    ]


class CommandBufferBeginInfo(ct.Structure):
    _fields_ = [("sType", U32), ("pNext", P), ("flags", U32), ("pInheritanceInfo", P)]


class MemoryBarrier(ct.Structure):
    _fields_ = [("sType", U32), ("pNext", P), ("srcAccessMask", U32), ("dstAccessMask", U32)]


class SubmitInfo(ct.Structure):
    _fields_ = [
        ("sType", U32), ("pNext", P), ("waitSemaphoreCount", U32), ("pWaitSemaphores", P),
        ("pWaitDstStageMask", P), ("commandBufferCount", U32), ("pCommandBuffers", POINTER(Device)),
        ("signalSemaphoreCount", U32), ("pSignalSemaphores", P),
    ]


def _check(result: int, function, arguments: tuple) -> int:
    if result:
        raise BackendError(f"Vulkan {function.__name__} failed (VkResult {result})")
    return result


def load() -> ct.CDLL:
    """Load the system loader only on explicit Vulkan selection."""
    if sys.byteorder != "little":
        raise BackendError("the Vulkan backend needs a little-endian host")
    try:
        lib = ct.WinDLL("vulkan-1.dll") if sys.platform == "win32" else ct.CDLL("libvulkan.so.1")
    except OSError as exc:
        raise BackendError(f"cannot load Vulkan. {exc}") from exc

    def bind(name: str, *args, check: bool = True) -> None:
        try:
            func = getattr(lib, name)
        except AttributeError as exc:
            raise BackendError(f"Vulkan loader lacks {name}") from exc
        func.argtypes = args
        func.restype = c_int32 if check else None
        if check:
            func.errcheck = _check

    bind("vkCreateInstance", POINTER(InstanceCreateInfo), P, POINTER(Device))
    bind("vkDestroyInstance", Device, P, check=False)
    bind("vkEnumeratePhysicalDevices", Device, POINTER(U32), POINTER(Device))
    bind("vkGetPhysicalDeviceProperties", Device, POINTER(PhysicalDeviceProperties), check=False)
    bind("vkGetPhysicalDeviceMemoryProperties", Device, POINTER(PhysicalDeviceMemoryProperties), check=False)
    bind("vkGetPhysicalDeviceQueueFamilyProperties", Device, POINTER(U32), POINTER(QueueFamilyProperties), check=False)
    bind("vkCreateDevice", Device, POINTER(DeviceCreateInfo), P, POINTER(Device))
    bind("vkDestroyDevice", Device, P, check=False)
    bind("vkGetDeviceQueue", Device, U32, U32, POINTER(Device), check=False)
    for name, info in (
        ("Buffer", BufferCreateInfo), ("DescriptorSetLayout", DescriptorSetLayoutCreateInfo),
        ("DescriptorPool", DescriptorPoolCreateInfo), ("PipelineLayout", PipelineLayoutCreateInfo),
        ("CommandPool", CommandPoolCreateInfo), ("ShaderModule", ShaderModuleCreateInfo),
    ):
        bind("vkCreate" + name, Device, POINTER(info), P, POINTER(Handle))
        bind("vkDestroy" + name, Device, Handle, P, check=False)
    bind("vkGetBufferMemoryRequirements", Device, Handle, POINTER(MemoryRequirements), check=False)
    bind("vkAllocateMemory", Device, POINTER(MemoryAllocateInfo), P, POINTER(Handle))
    bind("vkFreeMemory", Device, Handle, P, check=False)
    bind("vkBindBufferMemory", Device, Handle, Handle, c_uint64)
    bind("vkMapMemory", Device, Handle, c_uint64, c_uint64, U32, POINTER(P))
    bind("vkUnmapMemory", Device, Handle, check=False)
    bind("vkAllocateDescriptorSets", Device, POINTER(DescriptorSetAllocateInfo), POINTER(Handle))
    bind("vkUpdateDescriptorSets", Device, U32, POINTER(WriteDescriptorSet), U32, P, check=False)
    bind("vkCreateComputePipelines", Device, Handle, U32, POINTER(ComputePipelineCreateInfo), P, POINTER(Handle))
    bind("vkDestroyPipeline", Device, Handle, P, check=False)
    bind("vkAllocateCommandBuffers", Device, POINTER(CommandBufferAllocateInfo), POINTER(Device))
    bind("vkResetCommandPool", Device, Handle, U32)
    bind("vkBeginCommandBuffer", Device, POINTER(CommandBufferBeginInfo))
    bind("vkCmdBindPipeline", Device, U32, Handle, check=False)
    bind("vkCmdBindDescriptorSets", Device, U32, Handle, U32, U32, POINTER(Handle), U32, P, check=False)
    bind("vkCmdPushConstants", Device, Handle, U32, U32, U32, P, check=False)
    bind("vkCmdDispatch", Device, U32, U32, U32, check=False)
    bind("vkCmdPipelineBarrier", Device, U32, U32, U32, U32, POINTER(MemoryBarrier), U32, P, U32, P, check=False)
    bind("vkEndCommandBuffer", Device)
    bind("vkQueueSubmit", Device, U32, POINTER(SubmitInfo), Handle)
    bind("vkQueueWaitIdle", Device)
    return lib
