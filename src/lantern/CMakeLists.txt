cmake_minimum_required(VERSION 3.27)
project(lantern)

# Single-config generators choose optimization flags when configuring.
get_property(LANTERN_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT LANTERN_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Lantern build type" FORCE)
endif()

set(TORCH_VERSION "2.15.0")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if (NOT DEFINED TORCH_PATH)
    if (DEFINED ENV{TORCH_PATH})
        set(TORCH_PATH "$ENV{TORCH_PATH}")
    else()
        set(TORCH_PATH "${CMAKE_CURRENT_BINARY_DIR}/libtorch/")
    endif()
endif()

message(STATUS "TORCH_PATH: ${TORCH_PATH}")

if (DEFINED ENV{CUDA} AND NOT "$ENV{CUDA}" STREQUAL "" AND NOT "$ENV{CUDA}" STREQUAL "cpu")
    string(REPLACE "\." "" CUDA_VERSION_NUMBER "$ENV{CUDA}")
    set(CUDA_VERSION "$ENV{CUDA}")
    message(STATUS "CUDA VERSION: $ENV{CUDA} | ${CUDA_VERSION} | ${CUDA_VERSION_NUMBER}")
    
    set(CAFFE2_USE_CUDNN 1)
    if (NOT DEFINED ENV{TORCH_CUDA_ARCH_LIST})
        if (CUDA_VERSION VERSION_LESS 13)
            set(ENV{TORCH_CUDA_ARCH_LIST} "6.1 7.5 8.0 8.6 8.9 9.0+PTX")
        else()
            set(ENV{TORCH_CUDA_ARCH_LIST} "7.5 8.0 8.6 8.9 9.0+PTX")
        endif()
    endif()
endif()

if (NOT EXISTS "${TORCH_PATH}")

    message(STATUS "TORCH_PATH doesn't exists yet. Downloading a pre-built binary.")

    if(DEFINED ENV{TORCH_URL})
        set(TORCH_URL "$ENV{TORCH_URL}")
    endif()

    # find an appropriate torch url
    if (NOT DEFINED TORCH_URL)
        message(STATUS "No `TORCH_URL` is defined. Will use the default URL.")

        if (APPLE)
            set(TORCH_URL "https://github.com/mlverse/libtorch-mac-m1/releases/download/LibTorch-for-R/libtorch-${CMAKE_HOST_SYSTEM_PROCESSOR}-v${TORCH_VERSION}.zip")
        elseif(WIN32)
            if (DEFINED CUDA_VERSION_NUMBER)    
                set(TORCH_URL "https://download.pytorch.org/libtorch/cu${CUDA_VERSION_NUMBER}/libtorch-win-shared-with-deps-${TORCH_VERSION}%2Bcu${CUDA_VERSION_NUMBER}.zip")
            else()
                set(TORCH_URL "https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-${TORCH_VERSION}%2Bcpu.zip")
            endif()
        elseif(UNIX)
            if (CUDA_VERSION_NUMBER MATCHES "^12[89]$")
                set(TORCH_URL "https://github.com/mlverse/libtorch-mac-m1/releases/download/LibTorch-for-R/libtorch-linux-cuda${CUDA_VERSION_NUMBER}-Release-x86_64-v${TORCH_VERSION}.zip")
            elseif (DEFINED CUDA_VERSION_NUMBER)
                set(TORCH_URL "https://download.pytorch.org/libtorch/cu${CUDA_VERSION_NUMBER}/libtorch-shared-with-deps-${TORCH_VERSION}%2Bcu${CUDA_VERSION_NUMBER}.zip")
            else()
                set(TORCH_URL "https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-${TORCH_VERSION}%2Bcpu.zip")
            endif()
        endif()
    endif()

    # now download torch
    message(STATUS "Downloading LibTorch from URL: ${TORCH_URL}")
    set(TORCH_DOWNLOAD_PATH "${CMAKE_CURRENT_BINARY_DIR}/libtorch.zip")
    file(DOWNLOAD "${TORCH_URL}" "${TORCH_DOWNLOAD_PATH}" STATUS torch_download_status)
    list(GET torch_download_status 0 torch_download_code)
    if (NOT torch_download_code EQUAL 0)
        list(GET torch_download_status 1 torch_download_message)
        file(REMOVE "${TORCH_DOWNLOAD_PATH}")
        message(FATAL_ERROR "Failed to download LibTorch from ${TORCH_URL}: ${torch_download_message}")
    endif()
    file(ARCHIVE_EXTRACT INPUT "${TORCH_DOWNLOAD_PATH}"  DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
    file(REMOVE "${TORCH_DOWNLOAD_PATH}") # cleanup the zip after extraction to save some space

endif()

if (DEFINED CUDA_VERSION_NUMBER)
    if (WIN32)
        find_package(CUDAToolkit)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")
        # Workaround issue with PyTorch NVTX headers
        # See https://discuss.pytorch.org/t/failed-to-find-nvtoolsext/179635/13?u=dfalbel
        if(CUDA_VERSION_NUMBER VERSION_GREATER_EQUAL 12)
            message(STATUS "PyTorch NVTX headers workaround: Yes")
            # only do this if nvToolsExt is not defined and CUDA::nvtx3 exists
            if(NOT TARGET CUDA::nvToolsExt AND TARGET CUDA::nvtx3)
                add_library(CUDA::nvToolsExt INTERFACE IMPORTED)
                # ensure that PyTorch is told to use NVTX3 headers
                target_compile_definitions(
                    CUDA::nvToolsExt INTERFACE
                    TORCH_CUDA_USE_NVTX3
                )
                target_link_libraries(CUDA::nvToolsExt INTERFACE CUDA::nvtx3)
            endif()
        endif()
    endif()
    enable_language(CUDA)
    add_compile_definitions("CUDA${CUDA_VERSION_NUMBER}")
endif()

set(CMAKE_PREFIX_PATH ${CMAKE_PREFIX_PATH} "${TORCH_PATH}")
# Fail early if TORCH_PATH or a reused build directory still contains an older
# runtime. Lantern and its generated bindings must use the same LibTorch release.
find_package(Torch ${TORCH_VERSION} EXACT REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

############################################################
# Library
############################################################

set(LANTERN_SRC 
    src/lantern.cpp
    src/TensorOptions.cpp
    src/Dtype.cpp
    src/Tensor.cpp
    src/Device.cpp
    src/utils.cpp
    src/MemoryFormat.cpp
    src/Generator.cpp
    src/QScheme.cpp
    src/TensorList.cpp
    src/Scalar.cpp
    src/Delete.cpp
    src/Reduction.cpp
    src/Quantization.cpp
    src/Autograd.cpp
    src/Function.cpp
    src/Layout.cpp
    src/Indexing.cpp
    src/Cuda.cpp
    src/NNUtilsRnn.cpp
    src/Storage.cpp
    src/Save.cpp
    src/Contrib/Sparsemax.cpp
    src/Threads.cpp
    src/Trace.cpp
    src/Stack.cpp
    src/Allocator.cpp
    src/Backends.cpp
    src/JITTypes.cpp
    src/ScriptModule.cpp
    src/IValue.cpp
    src/Compile.cpp
    src/Amp.cpp
    src/JITExecute.cpp
    src/Unpickler.cpp
    src/Ignite.cpp
)

if(APPLE)
  if('${CMAKE_HOST_SYSTEM_PROCESSOR}' STREQUAL 'arm64')
    set(LANTERN_SRC ${LANTERN_SRC} src/AllocatorMPS.cpp)
  endif()
endif()

if(DEFINED CUDA_VERSION_NUMBER)
 
  set(LANTERN_SRC 
      ${LANTERN_SRC} 
      src/AllocatorCuda.cpp
      src/Contrib/SortVertices/sort_vert_kernel.cu
      src/Contrib/SortVertices/sort_vert.cpp
  )
  
  set_source_files_properties(src/Cuda.cpp PROPERTIES COMPILE_DEFINITIONS __NVCC__)
  set_source_files_properties(src/Amp.cpp  PROPERTIES COMPILE_DEFINITIONS __NVCC__)
  
  add_library(lantern SHARED ${LANTERN_SRC})

  if (WIN32)  
    set_property(TARGET lantern PROPERTY CUDA_SEPARABLE_COMPILATION ON)
    if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
      # CUDA 13.2 CCCL headers reject MSVC's traditional preprocessor.
      # Forward the conforming preprocessor flag through NVCC to MSVC.
      target_compile_options(lantern PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>")
    endif()
    set_property(TARGET lantern PROPERTY CUDA_STANDARD 20)
  else()
    set_property(TARGET lantern PROPERTY CUDA_STANDARD 20)
  endif()
  
else()
  set(LANTERN_SRC 
      ${LANTERN_SRC} 
      src/Contrib/SortVertices/sort_vert_cpu.cpp
  )
  add_library(lantern SHARED ${LANTERN_SRC})
endif()

add_library(lantern::library ALIAS lantern)

target_include_directories(lantern PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

if (APPLE)
    set_property(TARGET lantern
        PROPERTY INSTALL_RPATH "@loader_path"
    )
elseif(UNIX)
    set_property(TARGET lantern
        PROPERTY INSTALL_RPATH "$ORIGIN"
    )
endif()

set_property(TARGET lantern
    PROPERTY PUBLIC_HEADER 
    ${PROJECT_SOURCE_DIR}/include/lantern/lantern.h
    ${PROJECT_SOURCE_DIR}/include/lantern/types.h
)

target_link_libraries(lantern ${TORCH_LIBRARIES})

set_property(TARGET lantern PROPERTY CXX_STANDARD 20)

## CPack

set(CPACK_GENERATOR ZIP)

# query version from the R package DESCRIPTION
file(READ "${PROJECT_SOURCE_DIR}/../../DESCRIPTION" DESC_CONTENTS)
string(REGEX MATCH "Version: ([0-9\\\\.]+)" DESC_CONTENTS "${DESC_CONTENTS}")
string(REGEX MATCH "[0-9\\\\.]+" CPACK_PACKAGE_VERSION "${DESC_CONTENTS}")
string(STRIP "${CPACK_PACKAGE_VERSION}" CPACK_PACKAGE_VERSION)

if(DEFINED CUDA_VERSION_NUMBER)
  set(CPACK_PACKAGE_VERSION ${CPACK_PACKAGE_VERSION}+cu${CUDA_VERSION_NUMBER})
else()
  set(CPACK_PACKAGE_VERSION ${CPACK_PACKAGE_VERSION}+cpu)
endif()

if (NOT WIN32)
    set(CPACK_PACKAGE_VERSION ${CPACK_PACKAGE_VERSION}+${CMAKE_SYSTEM_PROCESSOR})
endif()

include(CPack)

install(
    TARGETS lantern
    # LibTorch currently doesn't use the CPack defaults and installs
    # everything into `lib` even on Windows. We try to match that so
    # lantern.dll ends up in the same directory as torch.dll and friends.
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION lib
    ARCHIVE DESTINATION lib
    PUBLIC_HEADER DESTINATION include/lantern
)

option(BUNDLE_DEPENDENCIES "On or off" OFF)
if (BUNDLE_DEPENDENCIES)
    # The upstream Linux CUDA 13.2 archive is missing cuDNN's lazy-loaded
    # components. Include the matching runtime in self-contained packages.
    file(GLOB INSTALLED_CUDNN_COMPONENTS "${TORCH_PATH}/lib/libcudnn_*.so.9")
    list(LENGTH INSTALLED_CUDNN_COMPONENTS installed_cudnn_component_count)
    if (UNIX AND NOT APPLE AND CUDA_VERSION_NUMBER STREQUAL "132" AND
        TORCH_URL STREQUAL "https://download.pytorch.org/libtorch/cu132/libtorch-shared-with-deps-2.15.0%2Bcu132.zip" AND
        installed_cudnn_component_count LESS 9)
        set(CUDNN_ARCHIVE "${CMAKE_CURRENT_BINARY_DIR}/cudnn.zip")
        file(DOWNLOAD
            "https://files.pythonhosted.org/packages/ac/1b/ea72dd62f26ce3e0a7870b85148b75a5987507629b712deebeb87f7cce9a/nvidia_cudnn_cu13-9.26.0.51-py3-none-manylinux_2_27_x86_64.whl"
            "${CUDNN_ARCHIVE}" STATUS cudnn_download_status)
        list(GET cudnn_download_status 0 cudnn_download_code)
        if (NOT cudnn_download_code EQUAL 0)
            file(REMOVE "${CUDNN_ARCHIVE}")
            message(FATAL_ERROR "Failed to download cuDNN: ${cudnn_download_status}")
        endif()
        file(ARCHIVE_EXTRACT INPUT "${CUDNN_ARCHIVE}"
            DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/cudnn-wheel"
            PATTERNS "nvidia/cudnn/lib/libcudnn_*.so.9")
        file(GLOB CUDNN_COMPONENTS "${CMAKE_CURRENT_BINARY_DIR}/cudnn-wheel/nvidia/cudnn/lib/libcudnn_*.so.9")
        list(LENGTH CUDNN_COMPONENTS cudnn_component_count)
        if (NOT cudnn_component_count EQUAL 9)
            message(FATAL_ERROR "The cuDNN runtime archive is incomplete.")
        endif()
        file(COPY ${CUDNN_COMPONENTS} DESTINATION "${TORCH_PATH}/lib")
        file(REMOVE "${CUDNN_ARCHIVE}")
        file(REMOVE_RECURSE "${CMAKE_CURRENT_BINARY_DIR}/cudnn-wheel")
    endif()
    install(DIRECTORY ${TORCH_PATH} DESTINATION .)
    install(TARGETS lantern RUNTIME_DEPENDENCY_SET lantern_deps)
    install(RUNTIME_DEPENDENCY_SET lantern_deps
        DESTINATION lib
        DIRECTORIES "${TORCH_PATH}/lib/" "${CUDA_TOOLKIT_ROOT_DIR}/bin/"
        # Exclude glibc libraries - these must come from the host system.
        # Bundling glibc causes ABI conflicts because GLIBC_PRIVATE symbols
        # are unstable across versions. The build environment (Ubuntu 20.04,
        # glibc 2.31) differs from many target systems (e.g., Ubuntu 24.04,
        # glibc 2.39), causing "undefined symbol: _dl_catch_error" errors.
        PRE_EXCLUDE_REGEXES
            "^libc\\.so"
            "^libc-"
            "^libdl\\.so"
            "^libdl-"
            "^libpthread\\.so"
            "^libpthread-"
            "^librt\\.so"
            "^librt-"
            "^libm\\.so"
            "^libm-"
            "^ld-linux"
        POST_EXCLUDE_REGEXES
            "^/lib/"
            "^/lib64/"
            "^/usr/lib/"
        UNRESOLVED_DEPENDENCIES_VAR unresolved_deps
    )
endif()

############################################################
# Tests
############################################################

add_executable(lanterntest
    tests/init.cpp
    tests/main.cpp
)

target_include_directories(lanterntest PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    tests/
)

target_link_libraries(lanterntest ${CMAKE_DL_LIBS})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # lanternInit uses RTLD_DEEPBIND. A copy relocation for std::cout in the
    # test executable gives it a different stream object from LibTorch and
    # can crash the loader smoke test. -fPIE alone does not prevent this.
    target_compile_options(lanterntest PRIVATE -fPIC)
endif()
