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

# Rede de segurança: remove as sobrecargas de malloc dos containers dinâmicos do
# RLtools. Com DYNAMIC_ALLOCATION=false nos specs nada deveria alocar; com este
# define, qualquer tentativa vira erro de compilação em vez de falha em runtime.
zephyr_compile_definitions(RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS)

# A inferência é o caminho quente: -O3 -ffast-math só neste arquivo, o resto do
# firmware segue CONFIG_SPEED_OPTIMIZATIONS.
set_source_files_properties(src/policy.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math")
