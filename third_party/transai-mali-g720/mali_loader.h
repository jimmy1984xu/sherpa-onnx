#pragma once
#include <CL/cl.h>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
// Use the OEM's public OpenCL entry point. Vendor images may also expose Mali
// through the Android SP-HAL namespace under the generic EGL library name.
inline void* OpenMali() {
  const int flags=RTLD_NOW|RTLD_LOCAL|RTLD_NODELETE;
  if (void* driver=dlopen("libOpenCL.so",flags)) {
    auto platforms=reinterpret_cast<decltype(&clGetPlatformIDs)>(dlsym(driver,"clGetPlatformIDs"));
    cl_uint count=0;
    if(platforms&&platforms(0,nullptr,&count)==CL_SUCCESS&&count>0)return driver;
    dlclose(driver);
  }
#ifdef __ANDROID__
  void* support=dlopen("libvndksupport.so",RTLD_NOW|RTLD_LOCAL);
  using Load=void*(*)(const char*,int);
  auto load=support?reinterpret_cast<Load>(dlsym(support,"android_load_sphal_library")):nullptr;
  void* driver=load?load("/vendor/lib64/egl/libGLES_mali.so",flags):nullptr;
  if(support)dlclose(support);
  if(driver)return driver;
#endif
  const char* error=dlerror();
  throw std::runtime_error(std::string("Mali OpenCL unavailable: ")+(error?error:"loader error"));
}
