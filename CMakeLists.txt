cmake_minimum_required(VERSION 3.20)
project(sgmres LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SGMRES_NATIVE "Tune code generation for the build machine" ON)

find_package(Eigen3 3.4 REQUIRED NO_MODULE)

add_library(sgmres_options INTERFACE)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(sgmres_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow)
  if(SGMRES_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-march=native HAVE_MARCH_NATIVE)
    if(HAVE_MARCH_NATIVE)
      target_compile_options(sgmres_options INTERFACE -march=native)
    endif()
  endif()
elseif(MSVC)
  target_compile_options(sgmres_options INTERFACE /W4)
endif()

add_library(sgmres
  src/arnoldi.cpp
  src/gmres.cpp
  src/krylov_basis.cpp
  src/linalg.cpp
  src/problems.cpp
  src/sgmres.cpp
  src/sketch.cpp
  src/sketched_lstsq.cpp
)
target_include_directories(sgmres PUBLIC include)
target_link_libraries(sgmres PUBLIC Eigen3::Eigen PRIVATE sgmres_options)

add_executable(inspect apps/inspect.cpp)
target_link_libraries(inspect PRIVATE sgmres sgmres_options)

add_executable(solve apps/solve.cpp)
target_link_libraries(solve PRIVATE sgmres sgmres_options)

add_executable(basis apps/basis.cpp)
target_link_libraries(basis PRIVATE sgmres sgmres_options)

add_executable(bench apps/bench.cpp)
target_link_libraries(bench PRIVATE sgmres sgmres_options)

include(CTest)
if(BUILD_TESTING)
  function(sgmres_test name)
    add_executable(${name}_test tests/${name}_test.cpp)
    target_link_libraries(${name}_test PRIVATE sgmres sgmres_options)
    add_test(NAME ${name} COMMAND ${name}_test)
  endfunction()

  sgmres_test(problems)
  sgmres_test(arnoldi)
  sgmres_test(gmres)
  sgmres_test(krylov_basis)
  sgmres_test(linalg)
  sgmres_test(sgmres)
  sgmres_test(sketch)
  sgmres_test(sketched_lstsq)
endif()
