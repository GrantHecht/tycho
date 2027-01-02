# A wheel contains MKL, so it must carry the notices of exactly the MKL that it
# links. This compares notices/intel-mkl-*.txt with the files that come with the
# MKL found by FindMKL.cmake (MKL_CORE_LIBRARY). A difference stops the build of
# a wheel for other machines (fixed TYCHO_SIMD_ARCH) and is a warning otherwise.
function(tycho_check_mkl_notices notices_dir)
  if("${TYCHO_SIMD_ARCH}" STREQUAL "native")
    set(severity WARNING)
  else()
    set(severity FATAL_ERROR)
  endif()
  get_filename_component(library "${MKL_CORE_LIBRARY}" REALPATH)
  get_filename_component(library_dir "${library}" DIRECTORY)
  # oneAPI and PyPI on Linux: lib/../share; PyPI on Windows: Library/lib/../../share
  get_filename_component(licensing_dir
      "${library_dir}/../share/doc/mkl/licensing" ABSOLUTE)
  if(NOT EXISTS "${licensing_dir}/third-party-programs.txt")
    get_filename_component(licensing_dir
        "${library_dir}/../../share/doc/mkl/licensing" ABSOLUTE)
  endif()
  if(NOT EXISTS "${licensing_dir}/third-party-programs.txt")
    message(${severity} "No licence files found for the MKL in ${library_dir}, "
        "so ${notices_dir}/intel-mkl-*.txt cannot be compared with them.")
    return()
  endif()
  foreach(name license third-party-programs)
    set(notice "${notices_dir}/intel-mkl-${name}.txt")
    # The packages on PyPI have the licence elsewhere, without MKL's copyright line.
    if(name STREQUAL "license" AND NOT EXISTS "${licensing_dir}/license.txt")
      message(STATUS "MKL's licence is not in ${licensing_dir}, so ${notice} was not compared")
      continue()
    endif()
    file(READ "${licensing_dir}/${name}.txt" theirs)
    file(READ "${notice}" ours)
    # Git may check the notices out with Windows line ends.
    string(REPLACE "\r\n" "\n" theirs "${theirs}")
    string(REPLACE "\r\n" "\n" ours "${ours}")
    if(NOT "${theirs}" STREQUAL "${ours}")
      message(${severity} "${notice} does not belong to the MKL that is linked "
          "(${library}). Copy ${licensing_dir}/${name}.txt over it, or link the "
          "MKL version that it belongs to.")
    endif()
  endforeach()
  message(STATUS "Compared the MKL notices with the files in ${licensing_dir}")
endfunction()
