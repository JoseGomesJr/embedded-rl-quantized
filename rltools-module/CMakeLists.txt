# RLtools é header-only: nada é compilado aqui, só o include path é exposto.
#
# NÃO usar add_subdirectory() no repositório do RLtools nem o alvo
# RLtools::RLtools: o CMakeLists de topo dele chama find_package(HDF5/ZLIB/BLAS),
# usa FetchContent e aplica -march=native, tudo incompatível com cross-compilação.

if(CONFIG_RLTOOLS)
  set(RLTOOLS_DIR "${CMAKE_CURRENT_LIST_DIR}/../rl-tools"
      CACHE PATH "Raiz do repositório rl-tools")

  if(NOT EXISTS "${RLTOOLS_DIR}/include/rl_tools/version.h")
    message(FATAL_ERROR
      "RLtools não encontrado em ${RLTOOLS_DIR}. "
      "Ajuste -DRLTOOLS_DIR=<caminho para o clone do rl-tools>.")
  endif()

  zephyr_include_directories(${RLTOOLS_DIR}/include)
endif()
