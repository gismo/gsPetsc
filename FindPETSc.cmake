######################################################################
## FindPETSc.cmake
## This file is part of the G+Smo library.
##
## Author: H. Honnerova
######################################################################

if(NOT DEFINED PETSC_DIR OR PETSC_DIR STREQUAL "")
    set(PETSC_DIR "PETSC_DIR-NOTFOUND" CACHE STRING "Path to PETSc root directory")
    message(WARNING "PETSC_DIR is not set! Please specify the path to PETSc root directory.")
endif()

# A set PETSC_DIR is searched exclusively (a system PETSc must not win).
# An empty PETSC_ARCH denotes a prefix install.
if(PETSC_DIR)
    set(_petsc_inc_args HINTS ${PETSC_DIR}/${PETSC_ARCH}/include ${PETSC_DIR}/include NO_DEFAULT_PATH)
    set(_petsc_lib_args HINTS ${PETSC_DIR}/${PETSC_ARCH}/lib ${PETSC_DIR}/lib NO_DEFAULT_PATH)
else()
    set(_petsc_inc_args PATHS ${INCLUDE_INSTALL_DIR})
    set(_petsc_lib_args PATHS ${LIB_INSTALL_DIR})
endif()

unset(PETSC_INCLUDES CACHE)
unset(PETSC_LIBRARY CACHE)
unset(PETSC_INCLUDE_SRC CACHE)
unset(PETSC_INCLUDE_ARCH CACHE)

find_path(PETSC_INCLUDE_SRC
    NAMES petsc.h
    ${_petsc_inc_args}
    )

find_path(PETSC_INCLUDE_ARCH
    NAMES petscconf.h
    ${_petsc_inc_args}
    )

set(PETSC_INCLUDES ${PETSC_INCLUDE_SRC} ${PETSC_INCLUDE_ARCH} CACHE PATH "")

MESSAGE(STATUS "Found PETSc include: ${PETSC_INCLUDE_ARCH}")
MESSAGE(STATUS "Found PETSc include: ${PETSC_INCLUDE_SRC}")
MESSAGE(STATUS "Found PETSc include: ${PETSC_INCLUDES}")

  
find_library(PETSC_LIBRARY
    NAMES petsc
    ${_petsc_lib_args}
    )
  
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(PETSc DEFAULT_MSG PETSC_LIBRARY PETSC_INCLUDE_SRC PETSC_INCLUDE_ARCH)

mark_as_advanced(PETSC_INCLUDES PETSC_LIBRARY)

if(PETSC_FOUND)
    MESSAGE(STATUS "Found PETSc: ${PETSC_LIBRARY}")
endif()
