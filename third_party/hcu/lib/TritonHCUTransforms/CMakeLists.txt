set(TRITON_HCU1_INCLUDE_DIRS
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/amd/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../../amd/include
)

add_triton_library(TritonHCUWaspSupport
  WaspSplitPlan.cpp
  MlsGroup.cpp

  DEPENDS
  TritonGPUIR

  LINK_LIBS PUBLIC
  TritonGPUIR
)

target_include_directories(TritonHCUWaspSupport PRIVATE ${TRITON_HCU1_INCLUDE_DIRS})

add_triton_library(TritonHCUTransforms
  AccelerateHCUMatmul.cpp
  ApplyFuncHintsAndClean.cpp
  BufferLdsEncoding.cpp
  SelectBufferLdsConfig.cpp
  ConvertBufferLdsCopies.cpp
  ScheduleBufferToLds.cpp
  BlockPingpong.cpp
  ConsumerPingpong.cpp
  PrepareWaspSplitPlan.cpp
  MlsEncodingInsertion.cpp
  MlsStreamPipeline.cpp
  UTCWarmup.cpp
  RewriteTensorDescriptorToMLS.cpp
  ScaleMemoryPlan.cpp
  ScalePipeline.cpp
  MlsLowering.cpp
  UpdateAsyncWaitCount.cpp
  MmacGroup.cpp
  UtilityHCU.cpp

  DEPENDS
  TritonHCUPassesIncGen
  TritonAMDGPUIR
  TritonAMDGPUTransformsIncGen
  TritonGPUIR

  LINK_LIBS PUBLIC
  TritonAMDGPUIR
  TritonAMDGPUTransforms
  TritonGPUIR
  TritonAMDUtils
  TritonAMDAnalysis
)

target_include_directories(TritonHCUTransforms PRIVATE ${TRITON_HCU1_INCLUDE_DIRS})
