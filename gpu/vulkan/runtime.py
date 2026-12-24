"""Run packaged SPIR-V compute kernels on a Vulkan queue."""

from __future__ import annotations

import atexit
from array import array
from contextlib import ExitStack
import ctypes as ct
from ctypes import byref, pointer
from pathlib import Path
from threading import Lock

from gpu.backend import BackendError
from gpu.vulkan import vk

_API_VERSION = (1 << 22) | (1 << 12)  # Vulkan 1.1, SPIR-V 1.3
_PUSH_BYTES = 64
_THREADS = 64
_MAX_GROUPS = 65535  # Guaranteed in each dimension by Vulkan.


class Resident:
    """Immutable input reused across dispatches, e.g. a SLEIGH table or target list."""

    def __init__(self, data: array | bytes) -> None:
        self.data = data


class _Buffer:
    """One persistently mapped, coherent storage buffer."""

    def __init__(self, runtime: Runtime, size: int) -> None:
        self.size = size
        self.resident: Resident | None = None
        lib, device = runtime.lib, runtime.device
        self.buffer = vk.Handle()
        self.address = ct.c_void_p()
        info = vk.BufferCreateInfo(12, size=size, usage=0x20)  # VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        lib.vkCreateBuffer(device, byref(info), None, byref(self.buffer))
        with ExitStack() as cleanup:
            cleanup.callback(lib.vkDestroyBuffer, device, self.buffer, None)
            requirements = vk.MemoryRequirements()
            lib.vkGetBufferMemoryRequirements(device, self.buffer, byref(requirements))
            memory_type = next((i for i in runtime.memory_types if requirements.memoryTypeBits & (1 << i)), None)
            if memory_type is None:
                raise BackendError("Vulkan storage buffers need coherent host-visible memory")
            alloc = vk.MemoryAllocateInfo(5, allocationSize=requirements.size, memoryTypeIndex=memory_type)
            memory = vk.Handle()
            lib.vkAllocateMemory(device, byref(alloc), None, byref(memory))
            cleanup.callback(lib.vkFreeMemory, device, memory, None)
            lib.vkBindBufferMemory(device, self.buffer, memory, 0)
            lib.vkMapMemory(device, memory, 0, size, 0, byref(self.address))
            cleanup.callback(lib.vkUnmapMemory, device, memory)
            self._resources = cleanup.pop_all()

    def upload(self, source: array | bytes | Resident) -> None:
        if not source or source is self.resident:
            return
        self.resident = source if isinstance(source, Resident) else None
        data = source.data if isinstance(source, Resident) else source
        if isinstance(data, array):
            ct.memmove(self.address, data.buffer_info()[0], len(data) * data.itemsize)
        elif data:
            ct.memmove(self.address, data, len(data))

    def close(self) -> None:
        self._resources.close()


def _physical_device(lib: ct.CDLL, instance: vk.Device) -> tuple[int, vk.PhysicalDeviceProperties, int]:
    count = vk.U32()
    lib.vkEnumeratePhysicalDevices(instance, byref(count), None)
    devices = (vk.Device * count.value)()
    if count.value:
        lib.vkEnumeratePhysicalDevices(instance, byref(count), devices)
    choices = []
    for device in devices[:count.value]:
        props = vk.PhysicalDeviceProperties()
        lib.vkGetPhysicalDeviceProperties(device, byref(props))
        if props.apiVersion < _API_VERSION:
            continue
        size = vk.U32()
        lib.vkGetPhysicalDeviceQueueFamilyProperties(device, byref(size), None)
        families = (vk.QueueFamilyProperties * size.value)()
        lib.vkGetPhysicalDeviceQueueFamilyProperties(device, byref(size), families)
        for index, family in enumerate(families):
            if family.queueCount and family.queueFlags & vk.QUEUE_COMPUTE:
                choices.append((device, props, index))
                break
    if not choices:
        raise BackendError("no Vulkan 1.1 device with a compute queue is available")
    # Prefer discrete, integrated and virtual GPUs over software implementations.
    return min(choices, key=lambda item: {2: 0, 1: 1, 3: 2, 4: 4}.get(item[1].deviceType, 3))


class Runtime:
    """Share pipelines, a queue and bounded scratch space across synchronous batches."""

    def __init__(self) -> None:
        self.lib = vk.load()
        self._lock = Lock()
        self._closed = False
        self._pipelines: dict[str, vk.Handle] = {}
        self._buffers: dict[int, _Buffer] = {}
        with ExitStack() as resources:
            self._resources = resources
            self._open_device()
            self._create_layout()
            self._resources = resources.pop_all()

    def device_name(self) -> str:
        return self.name

    def _open_device(self) -> None:
        lib = self.lib
        app = vk.ApplicationInfo(0, pApplicationName=b"recr", apiVersion=_API_VERSION)
        info = vk.InstanceCreateInfo(1, pApplicationInfo=pointer(app))
        instance = vk.Device()
        lib.vkCreateInstance(byref(info), None, byref(instance))
        self._resources.callback(lib.vkDestroyInstance, instance, None)
        physical, props, family = _physical_device(lib, instance)
        self.name = props.deviceName.decode("utf-8", "replace")
        self.max_buffer_size = props.limits.maxStorageBufferRange
        memory = vk.PhysicalDeviceMemoryProperties()
        lib.vkGetPhysicalDeviceMemoryProperties(physical, byref(memory))
        flags = [item.propertyFlags for item in memory.memoryTypes[:memory.memoryTypeCount]]
        required = vk.HOST_VISIBLE | vk.HOST_COHERENT
        self.memory_types = sorted(
            (i for i, value in enumerate(flags) if value & required == required),
            key=lambda i: not flags[i] & vk.HOST_CACHED,
        )
        priority = ct.c_float(1)
        queue = vk.DeviceQueueCreateInfo(2, queueFamilyIndex=family, queueCount=1, pQueuePriorities=pointer(priority))
        create = vk.DeviceCreateInfo(3, queueCreateInfoCount=1, pQueueCreateInfos=pointer(queue))
        self.device = vk.Device()
        lib.vkCreateDevice(physical, byref(create), None, byref(self.device))
        self._resources.callback(lib.vkDestroyDevice, self.device, None)
        self.queue = vk.Device()
        lib.vkGetDeviceQueue(self.device, family, 0, byref(self.queue))
        self.pool = self._create("CommandPool", vk.CommandPoolCreateInfo(39, queueFamilyIndex=family))
        allocate = vk.CommandBufferAllocateInfo(40, commandPool=self.pool, commandBufferCount=1)
        self.command = vk.Device()
        lib.vkAllocateCommandBuffers(self.device, byref(allocate), byref(self.command))

    def _create(self, kind: str, info: ct.Structure) -> vk.Handle:
        handle = vk.Handle()
        getattr(self.lib, "vkCreate" + kind)(self.device, byref(info), None, byref(handle))
        self._resources.callback(getattr(self.lib, "vkDestroy" + kind), self.device, handle, None)
        return handle

    def _create_layout(self) -> None:
        bindings = (vk.DescriptorSetLayoutBinding * 4)(*(
            vk.DescriptorSetLayoutBinding(i, vk.STORAGE_BUFFER, 1, vk.COMPUTE) for i in range(4)
        ))
        layout = self._create("DescriptorSetLayout", vk.DescriptorSetLayoutCreateInfo(
            32, bindingCount=4, pBindings=bindings,
        ))
        size = vk.DescriptorPoolSize(vk.STORAGE_BUFFER, 4)
        pool = self._create("DescriptorPool", vk.DescriptorPoolCreateInfo(
            33, maxSets=1, poolSizeCount=1, pPoolSizes=pointer(size),
        ))
        alloc = vk.DescriptorSetAllocateInfo(34, descriptorPool=pool, descriptorSetCount=1, pSetLayouts=pointer(layout))
        self.descriptors = vk.Handle()
        self.lib.vkAllocateDescriptorSets(self.device, byref(alloc), byref(self.descriptors))
        push = vk.PushConstantRange(vk.COMPUTE, 0, _PUSH_BYTES)
        self.layout = self._create("PipelineLayout", vk.PipelineLayoutCreateInfo(
            30, setLayoutCount=1, pSetLayouts=pointer(layout), pushConstantRangeCount=1,
            pPushConstantRanges=pointer(push),
        ))

    def _pipeline(self, kernel: str) -> vk.Handle:
        if kernel not in self._pipelines:
            path = Path(__file__).with_name(kernel + ".spv")
            try:
                data = path.read_bytes()
            except FileNotFoundError as exc:
                raise BackendError(f"missing packaged Vulkan shader {path}") from exc
            code = (vk.U32 * (len(data) // 4)).from_buffer_copy(data)
            info = vk.ShaderModuleCreateInfo(16, codeSize=len(data), pCode=ct.addressof(code))
            module = vk.Handle()
            self.lib.vkCreateShaderModule(self.device, byref(info), None, byref(module))
            try:
                stage = vk.PipelineShaderStageCreateInfo(18, stage=vk.COMPUTE, module=module, pName=kernel.encode())
                create = vk.ComputePipelineCreateInfo(29, stage=stage, layout=self.layout)
                pipeline = vk.Handle()
                self.lib.vkCreateComputePipelines(self.device, 0, 1, byref(create), None, byref(pipeline))
                self._resources.callback(self.lib.vkDestroyPipeline, self.device, pipeline, None)
                self._pipelines[kernel] = pipeline
            finally:
                self.lib.vkDestroyShaderModule(self.device, module, None)
        return self._pipelines[kernel]

    def _buffer(self, index: int, size: int) -> _Buffer:
        size = max(4, (size + 3) & ~3)
        if size > self.max_buffer_size:
            raise BackendError(f"Vulkan storage buffer needs {size} bytes, device limit is {self.max_buffer_size}")
        buffer = self._buffers.get(index)
        if buffer is None or buffer.size < size:
            if buffer is not None:
                buffer.close()
                del self._buffers[index]
            buffer = _Buffer(self, size)
            self._buffers[index] = buffer
        return buffer

    def run(
        self, kernel: str, count: int, size: int, inputs: tuple[array | bytes | Resident, ...],
        params: tuple[int, ...] = (), *, hits: bool = False,
    ) -> bytes:
        """Dispatch one item per invocation (one workgroup per CFG for liveness).

        Hit lists start with an atomic count followed by four words per result.
        All other kernels write a fixed-size result for every item.
        """
        if not 0 < count < 1 << 32 or size <= 0 or len(inputs) > 3:
            raise BackendError(f"invalid Vulkan batch for {kernel}")
        constants = (vk.U32 * (_PUSH_BYTES // 4))(count, 0, *params)
        with self._lock:
            if self._closed:
                raise BackendError("Vulkan runtime is closed")
            pipeline = self._pipeline(kernel)
            buffers = []
            for i in range(3):
                source = inputs[i] if i < len(inputs) else b""
                data = source.data if isinstance(source, Resident) else source
                buffer = self._buffer(i, memoryview(data).nbytes)
                buffer.upload(source)
                buffers.append(buffer)
            output = self._buffer(3, size + (4 if hits else 0))
            if hits:
                ct.memset(output.address, 0, 4)
            buffers.append(output)
            self._submit(pipeline, buffers, constants, count, kernel == "linkLiveness")
            address = output.address.value
            if hits:
                used = vk.U32.from_address(address).value * 16
                if used > size:
                    raise BackendError(f"Vulkan {kernel} exceeded the batch's result capacity")
                address += 4
                size = used
            return ct.string_at(address, size)

    def _submit(self, pipeline, buffers, constants, count: int, per_group: bool) -> None:
        lib, cmd = self.lib, self.command
        lib.vkResetCommandPool(self.device, self.pool, 0)
        writes = (vk.WriteDescriptorSet * 4)()
        for i, buffer in enumerate(buffers):
            info = vk.DescriptorBufferInfo(buffer.buffer, 0, buffer.size)
            writes[i] = vk.WriteDescriptorSet(
                35, dstSet=self.descriptors, dstBinding=i, descriptorCount=1,
                descriptorType=vk.STORAGE_BUFFER, pBufferInfo=pointer(info),
            )
        lib.vkUpdateDescriptorSets(self.device, len(writes), writes, 0, None)
        lib.vkBeginCommandBuffer(cmd, byref(vk.CommandBufferBeginInfo(42, flags=1)))
        lib.vkCmdBindPipeline(cmd, vk.COMPUTE_BIND_POINT, pipeline)
        lib.vkCmdBindDescriptorSets(cmd, vk.COMPUTE_BIND_POINT, self.layout, 0, 1, byref(self.descriptors), 0, None)
        width = 1 if per_group else _THREADS
        for first in range(0, count, _MAX_GROUPS * width):
            constants[1] = first
            lib.vkCmdPushConstants(cmd, self.layout, vk.COMPUTE, 0, _PUSH_BYTES, constants)
            lib.vkCmdDispatch(cmd, min(_MAX_GROUPS, (count - first + width - 1) // width), 1, 1)
        # Make shader writes visible to the host before waiting on the queue.
        barrier = vk.MemoryBarrier(46, srcAccessMask=0x40, dstAccessMask=0x2000)
        lib.vkCmdPipelineBarrier(cmd, 0x800, 0x4000, 0, 1, byref(barrier), 0, None, 0, None)
        lib.vkEndCommandBuffer(cmd)
        submit = vk.SubmitInfo(4, commandBufferCount=1, pCommandBuffers=pointer(cmd))
        lib.vkQueueSubmit(self.queue, 1, byref(submit), 0)
        lib.vkQueueWaitIdle(self.queue)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for buffer in self._buffers.values():
                buffer.close()
            self._buffers.clear()
            self._pipelines.clear()
            self._resources.close()


_runtime: Runtime | None = None
_lock = Lock()


def library() -> Runtime:
    global _runtime
    with _lock:
        if _runtime is None or _runtime._closed:
            _runtime = Runtime()
        return _runtime


@atexit.register
def _shutdown() -> None:
    if _runtime is not None:
        _runtime.close()
