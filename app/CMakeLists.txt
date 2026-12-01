cmake_minimum_required(VERSION 3.20.0)

# Registra o módulo do RLtools ANTES do find_package(Zephyr) -- assim não é
# preciso passar -DZEPHYR_EXTRA_MODULES nem exportar variável de ambiente.
list(APPEND ZEPHYR_EXTRA_MODULES ${CMAKE_CURRENT_LIST_DIR}/../rltools-module)

# Board root da extensão da MiniSTM32H743 (boards/weact/mini_stm32h743), que
# acrescenta o runner openocd/ST-Link sem tocar na árvore do Zephyr.
list(APPEND BOARD_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(rl_policy_selftest)

target_sources(app PRIVATE
  src/main.c
  src/policy.cpp
)
target_sources_ifdef(CONFIG_TIMING_FUNCTIONS app PRIVATE src/bench.c)

set(POLICY_ARTIFACT ${CMAKE_CURRENT_LIST_DIR}/../quantizacao/artefatos/float CACHE PATH "diretório do artefato de política")
target_include_directories(app PRIVATE ${POLICY_ARTIFACT})
file(READ ${POLICY_ARTIFACT}/artefato.json POLICY_MANIFEST)
string(JSON POLICY_DEFINE GET ${POLICY_MANIFEST} define)
if(POLICY_DEFINE)
  target_compile_definitions(app PRIVATE ${POLICY_DEFINE})
endif()

# Rede de segurança: remove as sobrecargas de malloc dos containers dinâmicos do
# RLtools. Com DYNAMIC_ALLOCATION=false nos specs nada deveria alocar; com este
# define, qualquer tentativa vira erro de compilação em vez de falha em runtime.
zephyr_compile_definitions(RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS)

# A inferência é o caminho quente: -O3 -ffast-math só neste arquivo, o resto do
# firmware segue CONFIG_SPEED_OPTIMIZATIONS.
set_source_files_properties(src/policy.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math")
