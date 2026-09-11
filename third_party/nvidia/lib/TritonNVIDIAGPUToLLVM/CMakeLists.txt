# Kept in the TLE transforms directory for discoverability, but depends on
# NVIDIA-only lowering helpers and must not be built into TritonTLETransforms.
set(_TLE_NVIDIA_SOURCES "")
if(FLAGTREE_TLE)
    list(APPEND _TLE_NVIDIA_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../tle/dialect/lib/Transforms/ExtractTileStoreNvidiaToLLVM.cpp")
    set(_TLE_LIBS
        TritonTLEAnalysis
        TleToLLVM # flagtree tle raw
        TritonTLETransforms
    )
    if(FLAGCX_ENABLED)
        list(APPEND _TLE_LIBS FlagCxToLLVM)
    endif()
else()
    set(_TLE_LIBS "")
endif()

add_triton_library(TritonNVIDIAGPUToLLVM
    ConvertLayoutOpToLLVM.cpp
    ConvertWarpSpecializeToLLVM.cpp
    MemoryOpToLLVM.cpp
    ${_TLE_NVIDIA_SOURCES}
    DotOpToLLVM/MMAv2.cpp
    DotOpToLLVM/MMAv5.cpp
    DotOpToLLVM/WGMMA.cpp
    DotOpToLLVM.cpp
    ElementwiseOpToLLVM.cpp
    LoadStoreOpToLLVM.cpp
    BarrierOpToLLVM.cpp
    TritonGPUToLLVM.cpp
    TMAToLLVM.cpp
    SPMDOpToLLVM.cpp
    TensorMemoryToLLVM.cpp
    TensorPtrOpsToLLVM.cpp
    ClusterOpsToLLVM.cpp
    PTXAsmFormat.cpp
    Utility.cpp
    Fp4ToFpOpToLLVM.cpp
    TargetInfo.cpp
    Allocation.cpp

    DEPENDS
    TritonNVIDIAGPUConversionPassIncGen
    NVGPUAttrDefsIncGen
    TritonGPUTableGen
    TritonGPUAttrDefsIncGen
    TritonGPUCTAAttrIncGen
    TritonGPUTypeInterfacesIncGen
    TritonGPUOpInterfacesIncGen

    LINK_LIBS PUBLIC
    TritonAnalysis
    TritonGPUToLLVM
    TritonInstrumentToLLVM
    MLIRReconcileUnrealizedCasts
    NVGPUIR
    MLIRUBToLLVM
    ${_TLE_LIBS}
)
