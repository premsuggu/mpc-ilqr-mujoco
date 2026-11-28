cmake_minimum_required(VERSION 3.16)
project(humanoid_mpc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Suppress/adjust warnings by compiler
if(MSVC)
    # MSVC: disable warnings, optimize, allow big object files, and parallel compilation
    add_compile_options(/W0 /O2 /bigobj /MP)
else()
    # GCC/Clang
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -w")
endif()

# Find packages in conda environment
if(DEFINED ENV{CONDA_PREFIX})
    # CRITICAL: Put conda FIRST to avoid system libraries
    set(CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
    set(CMAKE_FIND_ROOT_PATH "$ENV{CONDA_PREFIX}")
    set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
    set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
    # Typical Unix-like layout
    include_directories("$ENV{CONDA_PREFIX}/include")
    include_directories("$ENV{CONDA_PREFIX}/include/eigen3")
    link_directories("$ENV{CONDA_PREFIX}/lib")
    # Conda on Windows uses Library/include and Library/lib
    if(WIN32)
        include_directories("$ENV{CONDA_PREFIX}/Library/include")
        include_directories("$ENV{CONDA_PREFIX}/Library/include/eigen3")
        link_directories("$ENV{CONDA_PREFIX}/Library/lib")
        add_definitions(-DNOMINMAX)
    endif()
endif()

# Include directories
include_directories(include)

# Find Rerun SDK
find_package(rerun_sdk REQUIRED CONFIG)

# Main executable only
add_executable(humanoid_mpc
    src/ilqr/robot_utils.cpp
    src/ilqr/config.cpp
    src/ilqr/norm.cpp
    src/ilqr/cost.cpp
    src/ilqr/derivatives.cpp
    src/ilqr/ilqr.cpp
    src/ilqr/mpc.cpp
    src/ilqr/plant.cpp
    src/rerun/rerun_logger.cpp
    main/humanoid_mpc.cpp
)

# NLP-based MPC executable (refactored with best practices)
add_executable(nlp_mpc
    src/nlp/nlp_utils.cpp
    src/nlp/sym_utils.cpp
    src/nlp/nlp_solver.cpp
    src/nlp/mpc_utils.cpp
    main/main_nlp.cpp
)

# Fix Pinocchio hidden symbol issue on Linux CI
if(UNIX AND NOT APPLE)
    # Force default visibility for all symbols (fixes hidden symbol errors)
    target_compile_options(humanoid_mpc PRIVATE -fvisibility=default)
    target_compile_options(nlp_mpc PRIVATE -fvisibility=default)
    # Force linker to include all dependencies
    target_link_options(humanoid_mpc PRIVATE -Wl,--no-as-needed)
    target_link_options(nlp_mpc PRIVATE -Wl,--no-as-needed)
endif()

# Link libraries
# GLFW library name differs across platforms in Conda (glfw on Unix, glfw3dll on Windows)
set(GLFW_LIB_NAME glfw)
if(WIN32)
    # Conda-forge provides glfw3dll.lib on Windows
    set(GLFW_LIB_NAME glfw3dll)
endif()

target_link_libraries(humanoid_mpc
    mujoco
    pinocchio_default
    pinocchio_parsers
    pinocchio_casadi
    casadi
    yaml-cpp
    ${GLFW_LIB_NAME}
    rerun_sdk
)

target_link_libraries(nlp_mpc
    mujoco
    pinocchio_default
    pinocchio_parsers
    pinocchio_casadi
    casadi
    yaml-cpp
    ${GLFW_LIB_NAME}
)

if(UNIX AND NOT APPLE)
    # Linux-specific system libs
    target_link_libraries(humanoid_mpc GL pthread dl)
    target_link_libraries(nlp_mpc GL pthread dl)
    # Explicitly link Pinocchio transitive dependencies (fixes hidden symbol errors)
    target_link_libraries(humanoid_mpc 
        urdfdom_model
        urdfdom_world
        console_bridge
    )
    target_link_libraries(nlp_mpc 
        urdfdom_model
        urdfdom_world
        console_bridge
    )
elseif(WIN32)
    # Windows system libs typically required by OpenGL/GLFW
    target_link_libraries(humanoid_mpc opengl32 user32 gdi32 shell32)
    target_link_libraries(nlp_mpc opengl32 user32 gdi32 shell32)
endif()

# Compiler flags for main executable only
if(NOT MSVC)
    target_compile_options(humanoid_mpc PRIVATE -O3)
    target_compile_options(nlp_mpc PRIVATE -O3)
endif()

# Unit test: RobotUtils::linearizeDynamicsFD dimension/correctness regression guard
# (see tests/ilqr/test_linearize_fd.cpp). Only depends on MuJoCo + Eigen, unlike the main
# executables, since RobotUtils itself has no Pinocchio/CasADi dependency.
option(BUILD_TESTS "Build unit tests under tests/" ON)
if(BUILD_TESTS)
    add_executable(test_linearize_fd
        src/ilqr/robot_utils.cpp
        tests/ilqr/test_linearize_fd.cpp
    )
    target_link_libraries(test_linearize_fd mujoco)
    if(UNIX AND NOT APPLE)
        target_compile_options(test_linearize_fd PRIVATE -fvisibility=default)
        target_link_options(test_linearize_fd PRIVATE -Wl,--no-as-needed)
        target_link_libraries(test_linearize_fd GL pthread dl)
    endif()

    # Unit test: thread pool + RobotUtils per-worker buffers give bit-identical results
    # (tests/ilqr/test_parallel_solver.cpp, docs/work-log.md Phase 35 Phase B). MuJoCo only.
    add_executable(test_parallel_solver
        src/ilqr/robot_utils.cpp
        tests/ilqr/test_parallel_solver.cpp
    )
    target_link_libraries(test_parallel_solver mujoco)
    if(UNIX AND NOT APPLE)
        target_compile_options(test_parallel_solver PRIVATE -fvisibility=default)
        target_link_options(test_parallel_solver PRIVATE -Wl,--no-as-needed)
        target_link_libraries(test_parallel_solver GL pthread dl)
    endif()

    # Unit test: realism-test plant (tests/ilqr/test_plant.cpp, docs/work-log.md Phase 35 Phase D).
    add_executable(test_plant
        src/ilqr/robot_utils.cpp
        src/ilqr/plant.cpp
        tests/ilqr/test_plant.cpp
    )
    target_link_libraries(test_plant mujoco)
    if(UNIX AND NOT APPLE)
        target_compile_options(test_plant PRIVATE -fvisibility=default)
        target_link_options(test_plant PRIVATE -Wl,--no-as-needed)
        target_link_libraries(test_plant GL pthread dl)
    endif()

    # Unit test: actuator-aware gravity compensation + control reference (RobotUtils only;
    # see tests/ilqr/test_actuator_control_reference.cpp and docs/work-log.md Phase 31).
    add_executable(test_actuator_control_reference
        src/ilqr/robot_utils.cpp
        tests/ilqr/test_actuator_control_reference.cpp
    )
    target_link_libraries(test_actuator_control_reference mujoco)
    if(UNIX AND NOT APPLE)
        target_compile_options(test_actuator_control_reference PRIVATE -fvisibility=default)
        target_link_options(test_actuator_control_reference PRIVATE -Wl,--no-as-needed)
        target_link_libraries(test_actuator_control_reference GL pthread dl)
    endif()

    # Unit test: symDerivatives::UprightGrad quaternion-block correctness (see
    # tests/ilqr/test_upright_gradient.cpp and docs/work-log.md Phase 19). Needs Pinocchio/CasADi
    # (symDerivatives' actual dependencies), unlike test_linearize_fd.
    add_executable(test_upright_gradient
        src/ilqr/derivatives.cpp
        src/ilqr/cost.cpp
        src/ilqr/norm.cpp
        tests/ilqr/test_upright_gradient.cpp
    )
    target_link_libraries(test_upright_gradient
        pinocchio_default
        pinocchio_parsers
        pinocchio_casadi
        casadi
    )
    if(UNIX AND NOT APPLE)
        target_compile_options(test_upright_gradient PRIVATE -fvisibility=default)
        target_link_options(test_upright_gradient PRIVATE -Wl,--no-as-needed)
        target_link_libraries(test_upright_gradient GL pthread dl urdfdom_model urdfdom_world console_bridge)
    endif()

    # Tests that need the full iLQR/MPC stack (RobotUtils + symDerivatives + iLQR + MPC + YAML
    # config), linked exactly like humanoid_mpc minus Rerun/GLFW. See docs/work-log.md Phase 30.
    function(add_ilqr_stack_test name source)
        add_executable(${name}
            src/ilqr/robot_utils.cpp
            src/ilqr/config.cpp
            src/ilqr/norm.cpp
            src/ilqr/cost.cpp
            src/ilqr/derivatives.cpp
            src/ilqr/ilqr.cpp
            src/ilqr/mpc.cpp
            ${source}
        )
        target_link_libraries(${name} mujoco pinocchio_default pinocchio_parsers pinocchio_casadi
                              casadi yaml-cpp)
        if(UNIX AND NOT APPLE)
            target_compile_options(${name} PRIVATE -fvisibility=default)
            target_link_options(${name} PRIVATE -Wl,--no-as-needed)
            target_link_libraries(${name} GL pthread dl urdfdom_model urdfdom_world console_bridge)
        endif()
    endfunction()

    # Unit test: cost gradient (lx_/lu_) vs finite differences of computeTotalCost(), all nodes.
    add_ilqr_stack_test(test_cost_gradient_consistency tests/ilqr/test_cost_gradient_consistency.cpp)
    # Integration test: MPC::stepOnce reference-clock bookkeeping on success and failure.
    add_ilqr_stack_test(test_mpc_step tests/ilqr/test_mpc_step.cpp)
endif()

# Optional profiling flag (OFF by default for zero overhead)
option(ENABLE_PROFILING "Enable performance profiling" OFF)
if(ENABLE_PROFILING)
    target_compile_definitions(humanoid_mpc PRIVATE ENABLE_PROFILING)
    message(STATUS "Performance profiling: ENABLED")
else()
    message(STATUS "Performance profiling: DISABLED (use -DENABLE_PROFILING=ON to enable)")
endif()
