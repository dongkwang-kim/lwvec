cmake_minimum_required(VERSION 3.16)
project(reflexdb CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(REFLEXDB_BUILD_TESTS "Build tests" ON)
option(REFLEXDB_BUILD_BENCH "Build benchmarks" ON)
option(REFLEXDB_SANITIZE "Build with -fsanitize=address,undefined (or thread with REFLEXDB_TSAN)" OFF)
option(REFLEXDB_TSAN "Use ThreadSanitizer when REFLEXDB_SANITIZE is on" OFF)

# No -march flags: SIMD kernels carry their own target attributes and are chosen at run time (see src/simd.cpp).
add_library(reflexdb STATIC
  src/index.cpp
  src/rabitq.cpp
  src/simd.cpp
  src/simd_x86.cpp
  src/simd_neon.cpp
  src/store.cpp
  src/reflexdb_c.cpp)
set_target_properties(reflexdb PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(reflexdb PUBLIC include PRIVATE src)
target_compile_options(reflexdb PRIVATE -Wall -Wextra -Wno-unused-parameter)
find_package(Threads REQUIRED)
target_link_libraries(reflexdb PUBLIC Threads::Threads)

# shared library with the C API (ctypes, JNI)
add_library(reflexdb_c SHARED src/reflexdb_c.cpp)
target_link_libraries(reflexdb_c PRIVATE reflexdb)
target_include_directories(reflexdb_c PUBLIC include)

if(REFLEXDB_SANITIZE)
  if(REFLEXDB_TSAN)
    set(SAN -fsanitize=thread)
  else()
    set(SAN -fsanitize=address,undefined)
  endif()
  target_compile_options(reflexdb PUBLIC ${SAN} -fno-omit-frame-pointer -g)
  target_link_options(reflexdb PUBLIC ${SAN})
endif()

if(REFLEXDB_BUILD_TESTS)
  enable_testing()
  add_executable(reflexdb_test tests/test_main.cpp)
  target_include_directories(reflexdb_test PRIVATE src)
  target_link_libraries(reflexdb_test reflexdb)
  add_test(NAME reflexdb_test COMMAND reflexdb_test)
endif()

if(REFLEXDB_BUILD_BENCH)
  add_executable(bench_stream bench/bench_stream.cpp)
  target_link_libraries(bench_stream reflexdb)
endif()
