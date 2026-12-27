cmake_minimum_required(VERSION 4.3)

if(CMAKE_HOST_WIN32)
    set(CMAKE_CUDA_FLAGS "-allow-unsupported-compiler")
elseif(CMAKE_HOST_LINUX AND NOT DEFINED ENV{CUDACXX} AND NOT DEFINED ENV{CUDA_PATH})
    # CLion launched from the desktop may not inherit the terminal's CUDA path.
    find_program(CMAKE_CUDA_COMPILER NAMES nvcc PATHS /usr/local/cuda/bin)
endif()

project(CUDAlabs LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
enable_testing()

add_executable(lab1_cuda main.cu)
add_executable(lab1_benchmark benchmark.cu)

add_executable(lab2_prewitt lab2_prewitt.cu)
add_executable(lab2_benchmark lab2_benchmark.cu)

add_executable(lab3_spectral_angle lab3_spectral_angle.cu)
add_executable(lab3_benchmark lab3_benchmark.cu)

add_executable(lab4_determinant lab4_determinant.cu)
add_executable(lab4_benchmark lab4_benchmark.cu)
target_compile_options(lab4_determinant PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(lab5_odd_even lab5_odd_even.cu)
add_executable(lab5_benchmark lab5_benchmark.cu)
target_compile_options(lab5_odd_even PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(kp_raytracing kp_raytracing.cu)
add_executable(kp_geometry_test tests/kp_geometry.cu)
add_test(NAME kp_geometry COMMAND kp_geometry_test)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS kp_raytracing.cu)
file(READ "kp_raytracing.cu" KP_CHECKER)
configure_file(coursework/benchmark.cu.in kp_benchmark.cu @ONLY)
add_executable(kp_benchmark "${CMAKE_CURRENT_BINARY_DIR}/kp_benchmark.cu")
string(TOUPPER "${CMAKE_BUILD_TYPE}" KP_CONFIG)
string(REPLACE ";" "+" KP_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
target_compile_definitions(kp_benchmark PRIVATE
    KP_BUILD_FLAGS="${CMAKE_CUDA_FLAGS_${KP_CONFIG}} --fmad=false -ffp-contract=off -lineinfo C++17 sm_${KP_ARCHS}")
set(KP_TARGETS kp_raytracing kp_benchmark)

option(CUDALABS_BUILD_KP_LIVE "Build the windowed CUDA ray tracer" ${LINUX})
if(CUDALABS_BUILD_KP_LIVE)
    find_package(OpenGL QUIET)
    find_package(GLUT QUIET)
    if(OpenGL_FOUND AND GLUT_FOUND)
        add_executable(kp_live coursework/live.cu)
        target_link_libraries(kp_live PRIVATE OpenGL::GL GLUT::GLUT)
        target_compile_definitions(kp_live PRIVATE KP_SCENE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/coursework")
        list(APPEND KP_TARGETS kp_live)
    else()
        message(STATUS "Skipping kp_live: OpenGL and freeglut are required")
    endif()
endif()

foreach(target IN LISTS KP_TARGETS)
    target_compile_options(${target} PRIVATE -lineinfo --fmad=false -Werror=cross-execution-space-call)
    if(CMAKE_HOST_LINUX)
        target_compile_options(${target} PRIVATE -Xcompiler=-ffp-contract=off)
    endif()
endforeach()

find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME lab2_io COMMAND "${Python3_EXECUTABLE}"
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/image_labs.py" 2 $<TARGET_FILE:lab2_prewitt>)
    add_test(NAME lab3_io COMMAND "${Python3_EXECUTABLE}"
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/image_labs.py" 3 $<TARGET_FILE:lab3_spectral_angle>)
    add_test(NAME kp_io
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/kp.py"
                     $<TARGET_FILE:kp_raytracing>)
    add_custom_target(kp_preview
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/coursework/media.py"
                $<TARGET_FILE:kp_raytracing> "${CMAKE_CURRENT_SOURCE_DIR}/coursework/preview.txt"
                "${CMAKE_CURRENT_BINARY_DIR}/kp_preview.png"
        DEPENDS kp_raytracing VERBATIM)
    add_custom_target(kp_movie
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/coursework/media.py"
                $<TARGET_FILE:kp_raytracing> "${CMAKE_CURRENT_SOURCE_DIR}/coursework/film.txt"
                "${CMAKE_CURRENT_BINARY_DIR}/kp_movie.mp4"
        DEPENDS kp_raytracing VERBATIM)
    add_test(NAME lab4_io
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/lab4.py"
                     $<TARGET_FILE:lab4_determinant>)
    add_test(NAME lab5_io
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/lab5.py"
                     $<TARGET_FILE:lab5_odd_even>)
    add_custom_target(lab5_example
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/lab5.py"
                $<TARGET_FILE:lab5_odd_even> --example
        DEPENDS lab5_odd_even VERBATIM)
endif()

option(CUDALABS_BUILD_INTEROP_CHECK "Build the CUDA/OpenGL environment check for lab 6" ${LINUX})
option(CUDALABS_BUILD_LAB6 "Build the interactive CUDA/OpenGL lab and tests" ${LINUX})

if(CUDALABS_BUILD_INTEROP_CHECK OR CUDALABS_BUILD_LAB6)
    find_package(CUDAToolkit REQUIRED)
    find_package(OpenGL REQUIRED)
    find_package(GLUT REQUIRED)
    find_package(GLEW REQUIRED)

    function(add_interop_target target source)
        add_executable(${target} ${source})
        target_compile_options(${target} PRIVATE -Werror=cross-execution-space-call)
        target_link_libraries(${target} PRIVATE
            CUDA::cublas CUDA::curand OpenGL::GL OpenGL::GLU GLUT::GLUT GLEW::GLEW)

        if(UNIX)
            target_link_libraries(${target} PRIVATE m)
        endif()

    endfunction()
endif()

if(CUDALABS_BUILD_INTEROP_CHECK)
    add_interop_target(lab6_interop_check lab6_interop_check.cu)
endif()

if(CUDALABS_BUILD_LAB6)
    add_interop_target(lab6_nbody lab6_nbody.cu)
    add_executable(lab6_benchmark lab6_benchmark.cu)
    add_executable(lab6_tuning tests/lab6_tuning.cpp)
    add_interop_target(lab6_scene_test tests/lab6_scene.cu)
    target_compile_options(lab6_scene_test PRIVATE -lineinfo)
    add_test(NAME lab6_scene COMMAND lab6_scene_test)
endif()

add_executable(quadratic_equation quadratic_equation.cpp)
add_executable(bubble_sort bubble_sort.cpp)

if(MSVC)
    target_compile_options(quadratic_equation PRIVATE $<$<CONFIG:Debug>:/Z7>)
    target_compile_options(bubble_sort PRIVATE $<$<CONFIG:Debug>:/Z7>)
    target_compile_options(lab2_prewitt PRIVATE $<$<CONFIG:Debug>:-Xcompiler=/Z7>)
    target_compile_options(lab2_benchmark PRIVATE $<$<CONFIG:Debug>:-Xcompiler=/Z7>)
    target_compile_options(lab3_spectral_angle PRIVATE $<$<CONFIG:Debug>:-Xcompiler=/Z7>)
    target_compile_options(lab3_benchmark PRIVATE $<$<CONFIG:Debug>:-Xcompiler=/Z7>)
endif()
