# Krea 2 (Turbo & Raw) external image generation extension for Gufo (HIP/gfx1151).

gufo_extension_target(
  NAME gufo_krea2
  SOURCES
    image.cpp
    sampler.cpp
    weights.cpp
    tokenizer.cpp
    lora.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    PkgConfig::icu-uc
    PkgConfig::icu-i18n
)

if(TARGET gufo_krea2)
  target_include_directories(gufo_krea2 PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
  if(ENGINE_ENABLE_HIP)
    set_property(SOURCE "${GUFO_EXTENSION_BUILD_ROOT}/extension.cpp"
      APPEND PROPERTY COMPILE_DEFINITIONS ENGINE_ENABLE_HIP=1)
  endif()
endif()

gufo_extension_target(
  NAME gufo_krea2_hip
  SOURCES
    provider.cpp
  LINK_LIBRARIES
    gufo_krea2
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    hip::host
    roc::hipblas
    roc::hipblaslt
)

if(TARGET gufo_krea2_hip)
  gufo_extension_hip_sources(gufo_krea2_hip
    SOURCES
      hip/kernels.hip
      hip/attention.hip
      hip/dense.hip
      hip/dense_int8.hip
      hip/er_sde.hip
      hip/convolution.hip
      hip/pipeline.cpp
      hip/blas.cpp
      hip/memory.cpp
  )
  target_compile_definitions(gufo_krea2_hip PUBLIC ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_krea2_hip PRIVATE
    -O3
    $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>)
  set_source_files_properties(${GUFO_EXTENSION_BUILD_ROOT}/hip/attention.hip PROPERTIES
    COMPILE_OPTIONS
    "-gline-tables-only;-Xarch_device;-mllvm=-amdgpu-sched-strategy=iterative-ilp")
  target_include_directories(gufo_krea2_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/hip>"
  )
endif()

if(BUILD_TESTING AND NOT TARGET krea2_tests)
  add_custom_target(krea2_tests)
endif()

gufo_extension_target(
  NAME krea2_parity_test
  SOURCES
    tests/krea2_parity_test.cpp
  LINK_LIBRARIES
    gufo_krea2_hip
    gufo_krea2
    gufo_ext_hip
    gufo_ext_core
    gufo_ext_runtime
)
if(TARGET krea2_parity_test)
  add_test(NAME krea2.parity COMMAND krea2_parity_test)
  set_tests_properties(krea2.parity PROPERTIES
    LABELS "krea2;hip;gpu" SKIP_RETURN_CODE 77)
  add_dependencies(krea2_tests krea2_parity_test)
endif()

gufo_extension_target(
  NAME krea2_convrot_test
  SOURCES tests/krea2_convrot_test.cpp
  LINK_LIBRARIES gufo_krea2_hip hip::host
)
if(TARGET krea2_convrot_test)
  add_test(NAME krea2.convrot COMMAND krea2_convrot_test)
  set_tests_properties(krea2.convrot PROPERTIES
    LABELS "krea2;hip;gpu" SKIP_RETURN_CODE 77)
  add_dependencies(krea2_tests krea2_convrot_test)
endif()

gufo_extension_target(
  NAME krea2_sampler_test
  SOURCES tests/krea2_sampler_test.cpp
  LINK_LIBRARIES gufo_krea2_hip hip::host
)
if(TARGET krea2_sampler_test)
  add_test(NAME krea2.sampler COMMAND krea2_sampler_test)
  set_tests_properties(krea2.sampler PROPERTIES
    LABELS "krea2;hip;gpu" SKIP_RETURN_CODE 77)
  add_dependencies(krea2_tests krea2_sampler_test)
endif()
