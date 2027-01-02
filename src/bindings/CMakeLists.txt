set(_TYCHO_BINDINGS_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/vf
    ${CMAKE_CURRENT_SOURCE_DIR}/optimal_control
    ${CMAKE_CURRENT_SOURCE_DIR}/solvers
    ${CMAKE_CURRENT_SOURCE_DIR}/astro
    ${CMAKE_CURRENT_SOURCE_DIR}/integrators
)

if(TYCHO_NANOBIND_SPLIT)
    # Split mode loads nanobind's compiled part at import time from the
    # nanobind-backend package, so the binding targets only need both include trees.
    add_library(tycho_nanobind INTERFACE)
    target_include_directories(tycho_nanobind INTERFACE
        ${Python_INCLUDE_DIRS}
        ${NB_DIR}/include)
    if(WIN32)
        # nanobind_add_module links _tychopy to Python::SABIModule; reuse it here
        # so the PCH and heavy TUs see its Py_NO_LINK_LIB definition as well.
        target_link_libraries(tycho_nanobind INTERFACE Python::SABIModule)
    elseif(NOT APPLE)
        # nanobind-static passes these on in linked mode; the linker uses them to
        # drop unused functions.
        target_compile_options(tycho_nanobind INTERFACE
            $<${NB_OPT_SIZE}:-ffunction-sections -fdata-sections>)
    endif()
    set(_TYCHO_NANOBIND_TARGET tycho_nanobind)
else()
    # Ensure nanobind-static exists before pch_bindings uses it
    nanobind_build_library(nanobind-static)
    set(_TYCHO_NANOBIND_TARGET nanobind-static)
endif()

# Separate PCH compiled WITH TYCHO_PYTHON_BINDINGS so that nanobind headers
# are baked into the precompiled header used by _tychopy and its binding sources.
add_library(pch_bindings STATIC ${CMAKE_SOURCE_DIR}/src/pch.cpp)
target_precompile_headers(pch_bindings PRIVATE
    ${CMAKE_SOURCE_DIR}/src/pch.h
    ${CMAKE_CURRENT_SOURCE_DIR}/pch_nb.h
    ${CMAKE_SOURCE_DIR}/src/vf/tycho_vector_functions.h
    ${CMAKE_CURRENT_SOURCE_DIR}/vector_functions_bind.h
)
target_compile_definitions(pch_bindings PRIVATE TYCHO_PYTHON_BINDINGS)
target_include_directories(pch_bindings PRIVATE ${_TYCHO_SRC_INCLUDES} ${_TYCHO_BINDINGS_INCLUDES} ${INCLUDE_DIRS})
target_compile_options(pch_bindings PUBLIC ${BINDING_COMPILE_FLAGS})
# Timestamp-free PCH for ccache reuse across regenerations — see the matching
# option on the `pch` target in src/CMakeLists.txt for the rationale.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(pch_bindings PRIVATE -Xclang -fno-pch-timestamp)
endif()
target_link_libraries(pch_bindings PRIVATE ${_TYCHO_NANOBIND_TARGET})
# hven publishes HVEN_DEFAULT_IPM_THREADS as a PUBLIC compile definition because
# its public header ipm_options.h reads it, so a target that compiles hven
# headers has to LINK hven, not merely receive its include directory. Build-tree
# only, like every other link to hven here.
target_link_libraries(pch_bindings PRIVATE $<BUILD_INTERFACE:hven::hven>)

#-------------------------------------------------------------------------------
# Heavy binding TUs (>2.5 GB RSS) — compiled in the heavy_compile ninja pool,
# limiting concurrency to prevent OOM.
#-------------------------------------------------------------------------------
add_library(_tychopy_heavy OBJECT
    tycho_module.cpp
    optimal_control/generic_odes_build_part3.cpp
    optimal_control/generic_odes_build_part4.cpp
    optimal_control/generic_odes_build_part6.cpp
    astro/tycho_astro.cpp
    astro/kepler_utils.cpp
    astro/kepler_model.cpp
    astro/kepler_integrator.cpp
)
target_compile_options(_tychopy_heavy PRIVATE ${BINDING_COMPILE_FLAGS})
target_link_libraries(_tychopy_heavy PRIVATE ${_TYCHO_NANOBIND_TARGET})
target_link_libraries(_tychopy_heavy PRIVATE $<BUILD_INTERFACE:hven::hven>)
target_compile_definitions(_tychopy_heavy PRIVATE TYCHO_PYTHON_BINDINGS)
set_target_properties(_tychopy_heavy PROPERTIES DEFINE_SYMBOL "")
target_include_directories(_tychopy_heavy PRIVATE ${_TYCHO_SRC_INCLUDES} ${_TYCHO_BINDINGS_INCLUDES} ${INCLUDE_DIRS})
target_precompile_headers(_tychopy_heavy REUSE_FROM pch_bindings)
set_property(TARGET _tychopy_heavy PROPERTY JOB_POOL_COMPILE heavy_compile)

#-------------------------------------------------------------------------------
# _tychopy nanobind module — light/medium binding TUs only.
# Heavy TUs are compiled separately in _tychopy_heavy and linked as object files below.
#-------------------------------------------------------------------------------
set(_TYCHOPY_NANOBIND_ARGS)
if(TYCHO_NANOBIND_SPLIT)
    set(_TYCHOPY_NANOBIND_ARGS BACKEND_MODULE nanobind_backend)
endif()

nanobind_add_module(_tychopy
    ${_TYCHOPY_NANOBIND_ARGS}
    # Utils bindings
    utils_bind.cpp
    bump_allocator_bind.cpp
    # VectorFunctions bindings
    vf/tycho_vector_functions.cpp
    vf/vector_function_build_part1.cpp
    vf/vector_function_build_part2.cpp
    vf/args_seg_build_part1.cpp
    vf/args_seg_build_part2.cpp
    vf/args_seg_build_part3.cpp
    vf/args_seg_build_part4.cpp
    vf/args_seg_build_part5.cpp
    vf/bulk_operations_build.cpp
    vf/free_functions_build.cpp
    vf/matrix_function_build.cpp
    vf/python_arg_parsing.cpp
    # OptimalControl bindings
    optimal_control/tycho_optimal_control.cpp
    optimal_control/generic_odes_build_part1.cpp
    optimal_control/generic_odes_build_part2.cpp
    optimal_control/generic_odes_integrator_part1.cpp
    optimal_control/generic_odes_integrator_part2.cpp
    optimal_control/generic_odes_integrator_part3.cpp
    optimal_control/generic_odes_integrator_part4.cpp
    optimal_control/generic_odes_integrator_part6.cpp
    optimal_control/ode_phase_base_bind.cpp
    optimal_control/optimal_control_problem_bind.cpp
    optimal_control/lgl_interp_table_bind.cpp
    optimal_control/mesh_iterate_info_bind.cpp
    # Solvers bindings
    solvers/tycho_solvers.cpp
    solvers/optimization_problem_base.cpp
    solvers/hven_options_bind.cpp
    solvers/optimization_problem_bind.cpp
    solvers/jet_bind.cpp
    solvers/solve_types_bind.cpp
    solvers/engines_bind.cpp
    # Astro bindings
    astro/lambert_solvers_bind.cpp
    # Integrators bindings
    integrators/rk_coeffs_bind.cpp
)

if(TYCHO_NANOBIND_SPLIT)
    # A precompiled header must see exactly the definitions of the files that
    # use it, down to their spelling (Py_LIMITED_API), so copy the definitions
    # nanobind_add_module set on _tychopy instead of repeating them.
    get_target_property(_tychopy_compile_definitions _tychopy COMPILE_DEFINITIONS)
    target_compile_definitions(pch_bindings PRIVATE ${_tychopy_compile_definitions})
    target_compile_definitions(_tychopy_heavy PRIVATE ${_tychopy_compile_definitions})
endif()

target_compile_options(_tychopy PRIVATE ${BINDING_COMPILE_FLAGS})
set_property(TARGET _tychopy PROPERTY JOB_POOL_COMPILE heavy_compile)
target_compile_definitions(_tychopy PUBLIC TYCHO_PYTHON_BINDINGS)
# Prevent CMake from auto-defining _tychopy_EXPORTS on the module target; the macro
# is absent from the reused pch_bindings PCH, which causes a -Wclang-cl-pch mismatch.
set_target_properties(_tychopy PROPERTIES DEFINE_SYMBOL "")
target_link_libraries(_tychopy PUBLIC tycho)
if(TARGET tycho_extensions_bindings)
    target_link_libraries(_tychopy PUBLIC tycho_extensions_bindings)
    target_compile_definitions(_tychopy PRIVATE TYCHO_HAS_EXTENSIONS)
    target_compile_definitions(_tychopy_heavy PRIVATE TYCHO_HAS_EXTENSIONS)
    message(STATUS "tycho: extensions bindings enabled (TYCHO_HAS_EXTENSIONS defined)")
else()
    message(STATUS "tycho: extensions bindings disabled (TYCHO_HAS_EXTENSIONS undefined)")
endif()
target_sources(_tychopy PRIVATE $<TARGET_OBJECTS:_tychopy_heavy>)
target_include_directories(_tychopy PRIVATE ${_TYCHO_SRC_INCLUDES} ${_TYCHO_BINDINGS_INCLUDES} ${INCLUDE_DIRS})
target_precompile_headers(_tychopy REUSE_FROM pch_bindings)

if(APPLE)
    # macOS needs -bind_at_load and -undefined dynamic_lookup for Python modules
    target_link_options(_tychopy PRIVATE ${LINKER_FLAGS})
endif()
# Linux/Windows: tycho provides LINK_LIBS (MKL, threads, dl) transitively.
# Linux: no --no-undefined — Python symbols are resolved at runtime by the interpreter.

# Linux: keep the functions of a static MKL inside the module. When the module
# exports them and another library (Anaconda's NumPy, for example) has already
# made its own MKL visible in the process, the loader sends calls of this module
# to that other MKL. Windows exports only marked functions, and macOS has no MKL.
if(UNIX AND NOT APPLE)
    set(_TYCHOPY_MKL_ARCHIVES ${MKL_LIBRARIES})
    list(FILTER _TYCHOPY_MKL_ARCHIVES INCLUDE REGEX "\\.a$")
    if(_TYCHOPY_MKL_ARCHIVES)
        list(TRANSFORM _TYCHOPY_MKL_ARCHIVES REPLACE ".*/" "")
        list(JOIN _TYCHOPY_MKL_ARCHIVES ":" _TYCHOPY_MKL_ARCHIVES)
        target_link_options(_tychopy PRIVATE "LINKER:--exclude-libs,${_TYCHOPY_MKL_ARCHIVES}")
    endif()
endif()

# A wheel must find Intel's OpenMP library (package intel-openmp) on the user's
# machine: in <environment>/lib, seen from site-packages, or in lib/ beside the
# module (`uv pip install --target`). No folder of this machine may stay in the
# file; conda's compiler adds one through LDFLAGS.
if(SKBUILD AND UNIX AND NOT APPLE)
    set_target_properties(_tychopy PROPERTIES
        INSTALL_RPATH "\$ORIGIN/../../../lib;\$ORIGIN/lib"
        INSTALL_REMOVE_ENVIRONMENT_RPATH ON)
endif()
# Install rule for scikit-build-core: places _tychopy alongside the tychopy package in the wheel.
install(TARGETS _tychopy LIBRARY DESTINATION .)

# Windows: the module needs two files of Microsoft's Visual C++ runtime that neither
# Windows nor the Python of python.org or uv brings. wheels.yml names the folder of
# Visual Studio that has them, and tychopy/__init__.py lets Python look into
# tychopy/.libs. Microsoft allows passing them on only unmodified
# (notices/microsoft-vc-runtime.txt).
if(WIN32 AND SKBUILD)
    set(TYCHO_MSVC_RUNTIME_DIR "" CACHE PATH
        "Folder with the msvcp140.dll and msvcp140_atomic_wait.dll to put into the wheel (empty: none)")
    if(TYCHO_MSVC_RUNTIME_DIR)
        file(TO_CMAKE_PATH "${TYCHO_MSVC_RUNTIME_DIR}" _TYCHOPY_RUNTIME_DIR)
        foreach(_TYCHOPY_RUNTIME_FILE msvcp140.dll msvcp140_atomic_wait.dll)
            if(NOT EXISTS "${_TYCHOPY_RUNTIME_DIR}/${_TYCHOPY_RUNTIME_FILE}")
                message(FATAL_ERROR
                    "TYCHO_MSVC_RUNTIME_DIR: there is no ${_TYCHOPY_RUNTIME_FILE} in "
                    "${_TYCHOPY_RUNTIME_DIR}")
            endif()
            install(FILES "${_TYCHOPY_RUNTIME_DIR}/${_TYCHOPY_RUNTIME_FILE}"
                DESTINATION tychopy/.libs)
        endforeach()
    endif()
endif()

# Dev-install shortcut for PYTHON_LOCAL_INSTALL_DIR (e.g. config_and_build.sh):
# copies _tychopy.so + the pure-Python package + the committed stub snapshot
# directly to site-packages after every build. Skipped under scikit-build-core
# (see the SKBUILD guard in the root CMakeLists.txt).
if(PYTHON_LOCAL_INSTALL_DIR)
    # The two build modes produce different module file names. Python imports
    # the version-tagged file before the stable-ABI one, so a stale module of
    # the other kind would hide the freshly built one.
    if(TYCHO_NANOBIND_SPLIT)
        set(_TYCHOPY_OTHER_SUFFIX "${NB_SUFFIX}")
    else()
        set(_TYCHOPY_OTHER_SUFFIX "${NB_SUFFIX_S}")
    endif()
    if(_TYCHOPY_OTHER_SUFFIX)
        set(_TYCHOPY_REMOVE_OTHER
            COMMAND ${CMAKE_COMMAND} -E rm -f
                    ${PYTHON_LOCAL_INSTALL_DIR}/_tychopy${_TYCHOPY_OTHER_SUFFIX})
    else()
        set(_TYCHOPY_REMOVE_OTHER)
    endif()
    add_custom_command(TARGET _tychopy POST_BUILD
        # Ensure dest exists — `python -m site --user-site` returns a path
        # that may not exist yet on a fresh runner where no `pip install --user`
        # has ever been run; `cmake -E copy ... dest/` requires dest to exist.
        COMMAND ${CMAKE_COMMAND} -E make_directory ${PYTHON_LOCAL_INSTALL_DIR}
        ${_TYCHOPY_REMOVE_OTHER}
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:_tychopy> ${PYTHON_LOCAL_INSTALL_DIR}/
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${PYTHON_LOCAL_INSTALL_DIR}/tychopy
        COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/tychopy ${PYTHON_LOCAL_INSTALL_DIR}/tychopy
        # PEP 561 stubs at site-packages root (next to the .so).
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${PYTHON_LOCAL_INSTALL_DIR}/_tychopy
        COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_SOURCE_DIR}/tychopy/_stubs/_tychopy.pyi
                ${PYTHON_LOCAL_INSTALL_DIR}/
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                ${CMAKE_SOURCE_DIR}/tychopy/_stubs/_tychopy
                ${PYTHON_LOCAL_INSTALL_DIR}/_tychopy
        COMMENT "Installed _tychopy and tychopy package to ${PYTHON_LOCAL_INSTALL_DIR}"
    )
endif()

#-------------------------------------------------------------------------------
# Stub generation (nanobind_add_stub)
#-------------------------------------------------------------------------------
# Committed snapshot at <repo>/tychopy/_stubs/ regenerated by
# tychopy_stubs_snapshot; .github/workflows/docs-build.yml fails on drift
# (the regen + diff step shares the binding build with the docs site).

set(_TYCHOPY_STUB_DIR "${CMAKE_CURRENT_BINARY_DIR}/stubs")
file(MAKE_DIRECTORY "${_TYCHOPY_STUB_DIR}/_tychopy")

# Stub targets are EXCLUDE_FROM_ALL: stubs are review artifacts (committed
# under tychopy/_stubs/), refreshed only when an author runs
# `cmake --build build --target tychopy_stubs_snapshot` after a binding
# change. Building stubs by default would (a) waste work on every
# `cmake --build` and `pip wheel .` (the install rule reads from the
# committed snapshot, not the build-tree regen), and (b) require numpy
# in pip's isolated build env solely so stubgen can introspect
# nanobind::ndarray signatures — a build-time dependency that does not
# belong in build-system.requires when the wheel doesn't actually need
# fresh stubs.

# Wrapper: nanobind_add_stub unconditionally adds stub targets to the
# default ALL (its EXCLUDE_FROM_ALL keyword is only honored under
# INSTALL_TIME, see dep/nanobind/cmake/nanobind-config.cmake).
# Override the property post-hoc so every stub target is opt-in via
# tychopy_stubs_snapshot only. Centralizing the workaround here means
# new stub additions can't accidentally bring back the always-ALL
# behavior.
function(tycho_add_stub name)
    nanobind_add_stub(${name} ${ARGN})
    set_target_properties(${name} PROPERTIES EXCLUDE_FROM_ALL TRUE)
endfunction()

# Top-level _tychopy.pyi
# Note: INCLUDE_PRIVATE and EXCLUDE_DOCSTRINGS are boolean *flags* in
# nanobind_add_stub (nanobind-config.cmake) — passing them at all turns them
# ON regardless of any trailing TRUE/FALSE token. We want nanobind's defaults
# (private members excluded, docstrings included so they reach the .pyi for
# IDE hover), so neither flag is passed.
tycho_add_stub(_tychopy_stub
    MODULE _tychopy
    OUTPUT "${_TYCHOPY_STUB_DIR}/_tychopy.pyi"
    PYTHON_PATH "$<TARGET_FILE_DIR:_tychopy>"
    DEPENDS _tychopy
)

# rk_coeffs_bind populates _tychopy.optimal_control (no separate
# _tychopy.integrators submodule), so integrators is not a stub target.
set(_TYCHOPY_SUBMODULES vector_functions optimal_control solvers astro utils extensions)

foreach(_submod IN LISTS _TYCHOPY_SUBMODULES)
    tycho_add_stub(_tychopy_${_submod}_stub
        MODULE _tychopy.${_submod}
        OUTPUT "${_TYCHOPY_STUB_DIR}/_tychopy/${_submod}.pyi"
        PYTHON_PATH "$<TARGET_FILE_DIR:_tychopy>"
        DEPENDS _tychopy
    )
endforeach()

# Aggregate target — builds all stubs in one shot.
set(_TYCHOPY_ALL_STUB_TARGETS _tychopy_stub)
foreach(_submod IN LISTS _TYCHOPY_SUBMODULES)
    list(APPEND _TYCHOPY_ALL_STUB_TARGETS _tychopy_${_submod}_stub)
endforeach()
add_custom_target(tychopy_all_stubs DEPENDS ${_TYCHOPY_ALL_STUB_TARGETS})

# Snapshot target: regenerate all stubs into tychopy/_stubs/ after a binding
# change; commit the result. scripts/check_stubs_size.py catches empty stubs
# (stubgen ImportError); scripts/fix_stubs.py rewrites known nanobind quirks
# (see its module docstring).
#
# Staging-then-rename: validate the new snapshot in tychopy/_stubs.staging/
# before touching tychopy/_stubs/. The guarantee provided here is
# "the committed snapshot is never partially overwritten by a failed
# validation": if check_stubs_size.py or fix_stubs.py exits non-zero,
# the live tychopy/_stubs/ tree is untouched. The replacement step itself
# is *not* fully atomic — rm-then-rename leaves a brief window where the
# live dir is absent (POSIX rename(2) cannot replace a non-empty target
# directory). Acceptable because no concurrent process consumes the
# snapshot mid-build; CI runs in fresh clones and dev workflow can
# tolerate the millisecond window.
set(_TYCHOPY_SNAPSHOT_DIR "${PROJECT_SOURCE_DIR}/tychopy/_stubs")
set(_TYCHOPY_SNAPSHOT_STAGING "${PROJECT_SOURCE_DIR}/tychopy/_stubs.staging")
add_custom_target(tychopy_stubs_snapshot
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${_TYCHOPY_SNAPSHOT_STAGING}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_TYCHOPY_SNAPSHOT_STAGING}"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${_TYCHOPY_STUB_DIR}" "${_TYCHOPY_SNAPSHOT_STAGING}"
    COMMAND ${Python_EXECUTABLE} "${PROJECT_SOURCE_DIR}/scripts/check_stubs_size.py"
            "${_TYCHOPY_SNAPSHOT_STAGING}"
    COMMAND ${Python_EXECUTABLE} "${PROJECT_SOURCE_DIR}/scripts/fix_stubs.py"
            "${_TYCHOPY_SNAPSHOT_STAGING}"
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${_TYCHOPY_SNAPSHOT_DIR}"
    COMMAND ${CMAKE_COMMAND} -E rename
            "${_TYCHOPY_SNAPSHOT_STAGING}" "${_TYCHOPY_SNAPSHOT_DIR}"
    DEPENDS tychopy_all_stubs
    COMMENT "Refreshing tychopy/_stubs/ snapshot (with fix_stubs.py post-process) — commit the result"
    VERBATIM)

# Install committed stubs at site-packages ROOT — type-checkers look for
# _tychopy.pyi next to the _tychopy module, not nested under tychopy/.
install(FILES "${_TYCHOPY_SNAPSHOT_DIR}/_tychopy.pyi"
        DESTINATION ".")
install(DIRECTORY "${_TYCHOPY_SNAPSHOT_DIR}/_tychopy"
        DESTINATION "."
        FILES_MATCHING PATTERN "*.pyi")

# NOTE: no py.typed marker is shipped. The committed snapshot under
# tychopy/_stubs/_tychopy/*.pyi imports nested submodules (kepler, ode_6,
# ode_x, …) that nanobind_add_stub does not yet generate as separate .pyi
# files; shipping py.typed today would emit reportMissingImports on every
# downstream consumer. Add py.typed once the nested-submodule stubgen +
# fix_stubs.py extensions land.
