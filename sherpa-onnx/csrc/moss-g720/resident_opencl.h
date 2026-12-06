#pragma once
#include "mali_loader.h"
#include "program_binary.h"
#include "src/native/runtime/opencl/command_buffer.h"

#include <array>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>

namespace moss::gpu {

inline void Check(cl_int status, const std::string& operation) {
  if (status != CL_SUCCESS) {
    throw std::runtime_error(operation + " returned " + std::to_string(status));
  }
}

template <class F>
F Load(void* driver, const char* symbol) {
  auto fn = reinterpret_cast<F>(dlsym(driver, symbol));
  if (!fn) throw std::runtime_error(std::string("Mali symbol missing: ") + symbol);
  return fn;
}

template <class T>
using Release = cl_int(CL_API_CALL*)(T);

template <class T>
using Object = std::unique_ptr<std::remove_pointer_t<T>, Release<T>>;

template <class T>
Object<T> Take(T handle, Release<T> release, cl_int status, const char* operation) {
  Object<T> result(handle, release);
  Check(status, operation);
  return result;
}

struct OpenCl {
  void* driver = OpenMali();
#define MOSS_CL(name) decltype(&cl##name) name = Load<decltype(&cl##name)>(driver, "cl" #name)
  MOSS_CL(GetPlatformIDs);
  MOSS_CL(GetDeviceIDs);
  MOSS_CL(GetDeviceInfo);
  MOSS_CL(CreateContext);
  MOSS_CL(ReleaseContext);
  MOSS_CL(CreateCommandQueueWithProperties);
  MOSS_CL(ReleaseCommandQueue);
  MOSS_CL(ReleaseProgram);
  MOSS_CL(CreateKernel);
  MOSS_CL(ReleaseKernel);
  MOSS_CL(CreateBuffer);
  MOSS_CL(ReleaseMemObject);
  MOSS_CL(SetKernelArg);
  MOSS_CL(SetKernelExecInfo);
  MOSS_CL(EnqueueNDRangeKernel);
  MOSS_CL(EnqueueWriteBuffer);
  MOSS_CL(EnqueueReadBuffer);
  MOSS_CL(Finish);
  MOSS_CL(ReleaseEvent);
  MOSS_CL(WaitForEvents);
#undef MOSS_CL
};

using Mem = Object<cl_mem>;

class Device {
 public:
  enum class Scheduling { Standard, MossStreaming };

 private:
  const bool protect_device_buffers_;
  const Scheduling scheduling_;

 public:
  explicit Device(bool protect_device_buffers, Scheduling scheduling = Scheduling::Standard)
      : protect_device_buffers_(protect_device_buffers), scheduling_(scheduling) {
    cl_int status = CL_SUCCESS;
    Check(cl.GetPlatformIDs(1, &platform, nullptr), "clGetPlatformIDs");
    Check(cl.GetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &gpu, nullptr), "clGetDeviceIDs");
    size_t bytes = 0;
    Check(cl.GetDeviceInfo(gpu, CL_DEVICE_NAME, 0, nullptr, &bytes), "clGetDeviceInfo");
    std::string name(bytes, '\0');
    Check(cl.GetDeviceInfo(gpu, CL_DEVICE_NAME, name.size(), name.data(), nullptr), "clGetDeviceInfo");
    if (name.find("Mali-G720") == std::string::npos) throw std::runtime_error("Expected Mali-G720");
    std::cerr << name.c_str() << '\n';
    auto created_context = cl.CreateContext(nullptr, 1, &gpu, nullptr, nullptr, &status);
    context = Take(created_context, cl.ReleaseContext, status, "clCreateContext");
    queue = MakeQueue();
  }

  Object<cl_command_queue> MakeQueue() const {
    cl_int status = CL_SUCCESS;
    const cl_queue_properties props[] = {CL_QUEUE_PRIORITY_KHR, CL_QUEUE_PRIORITY_HIGH_KHR, 0};
    auto created_queue = cl.CreateCommandQueueWithProperties(
        context.get(), gpu, scheduling_ == Scheduling::MossStreaming ? props : nullptr, &status);
    return Take(created_queue, cl.ReleaseCommandQueue, status, "clCreateCommandQueueWithProperties");
  }

  Mem MakeDeviceBuffer(size_t bytes, const void* data = nullptr) const {
    return MakeBuffer(bytes, data, protect_device_buffers_ ? CL_MEM_HOST_NO_ACCESS : 0);
  }

  Mem MakeBuffer(size_t bytes, const void* data = nullptr, cl_mem_flags host_access = 0) const {
    cl_int status = CL_SUCCESS;
    const cl_mem_flags flags = (data ? CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR : CL_MEM_READ_WRITE) | host_access;
    auto buffer = cl.CreateBuffer(context.get(), flags, bytes, const_cast<void*>(data), &status);
    return Take(buffer, cl.ReleaseMemObject, status, "clCreateBuffer");
  }

  void Write(const Mem& buffer, const void* data, size_t bytes, size_t offset = 0) const {
    Check(cl.EnqueueWriteBuffer(queue.get(), buffer.get(), CL_TRUE, offset, bytes, data,
                                0, nullptr, nullptr), "test input upload");
  }

  void Read(const Mem& buffer, void* data, size_t bytes) const {
    Check(cl.EnqueueReadBuffer(queue.get(), buffer.get(), CL_TRUE, 0, bytes, data,
                               0, nullptr, nullptr), "test output read");
  }

  Object<cl_program> Program(const std::string& root, const char* name) const {
    return Object<cl_program>(
        transai::aot::Load(cl.driver, context.get(), queue.get(), root + "/gpu", name),
        cl.ReleaseProgram);
  }

  Object<cl_kernel> MakeKernel(const Object<cl_program>& program, const char* name) const {
    cl_int status = CL_SUCCESS;
    const auto handle = cl.CreateKernel(program.get(), name, &status);
    auto kernel = Take(handle, cl.ReleaseKernel, status, name);
    const std::string_view n(name);
    if (scheduling_ == Scheduling::MossStreaming &&
        (n.find("mmul") != std::string_view::npos || n == "sampler_head" ||
         n == "global_ffn_group_up" || n == "global_ffn_group_down")) {
      const cl_int batch = 1;
      Check(cl.SetKernelExecInfo(kernel.get(), CL_KERNEL_EXEC_INFO_WORKGROUP_BATCH_SIZE_ARM,
                                 sizeof(batch), &batch), name);
    }
    return kernel;
  }

  template <class... Args>
  void Arguments(cl_kernel kernel, const Args&... args) const {
    cl_uint index = 0;
    (Check(cl.SetKernelArg(kernel, index++, sizeof(args), &args), "clSetKernelArg"), ...);
  }

  template <class... Args>
  void Record(transai::opencl::CommandBuffer& plan, cl_kernel kernel, size_t global, size_t local,
              const Args&... args) const {
    Arguments(kernel, args...);
    transai::opencl::CommandDispatch dispatch;
    dispatch.kernel = kernel;
    dispatch.global[0] = global;
    dispatch.local[0] = local;
    plan.Add(dispatch);
  }

  template <class... Args>
  void Record2D(transai::opencl::CommandBuffer& plan, cl_kernel kernel,
                const std::array<size_t, 2>& global, const std::array<size_t, 2>& local,
                const Args&... args) const {
    Arguments(kernel, args...);
    transai::opencl::CommandDispatch dispatch;
    dispatch.kernel = kernel;
    dispatch.dimensions = 2;
    for (int i = 0; i < 2; ++i) {
      dispatch.global[i] = global[i];
      dispatch.local[i] = local[i];
    }
    plan.Add(dispatch);
  }

  template <class... Args>
  void Record3D(transai::opencl::CommandBuffer& plan, cl_kernel kernel,
                const std::array<size_t, 3>& global, const std::array<size_t, 3>& local,
                const Args&... args) const {
    Arguments(kernel, args...);
    transai::opencl::CommandDispatch dispatch;
    dispatch.kernel = kernel;
    dispatch.dimensions = 3;
    for (int i = 0; i < 3; ++i) {
      dispatch.global[i] = global[i];
      dispatch.local[i] = local[i];
    }
    plan.Add(dispatch);
  }

  OpenCl cl;
  cl_platform_id platform = nullptr;
  cl_device_id gpu = nullptr;
  Object<cl_context> context{nullptr, cl.ReleaseContext};
  Object<cl_command_queue> queue{nullptr, cl.ReleaseCommandQueue};
};

}  // namespace moss::gpu
