# SPDX-License-Identifier: Apache-2.0
#
# Acrescenta o runner openocd (ST-Link via SWD) à MiniSTM32H743.
# O board.cmake upstream continua valendo, então dfu-util e jlink seguem
# disponíveis -- este arquivo só soma.

# O .cfg entra por --cmd-pre-init em vez de --config de propósito. Com --config,
# runners/openocd.py:95 faz path.samefile(dirname(cfg), <board_dir>/support) sem
# antes checar se esse diretório existe -- e a placa upstream não tem support/,
# então o runner morre com FileNotFoundError antes de chamar o openocd. Como
# 'source <path absoluto>' e '-f <path>' são equivalentes para o openocd, e os
# comandos de --cmd-pre-init também são emitidos antes do init, o efeito é o
# mesmo sem esbarrar no bug.
board_runner_args(openocd "--cmd-pre-init=source ${CMAKE_CURRENT_LIST_DIR}/support/openocd.cfg")
# target/stm32h7x.cfg cria o alvo como $_CHIPNAME.cpu0 e não define _TARGETNAME,
# que é o default do runner. Mesmo argumento usado pela nucleo_h743zi.
board_runner_args(openocd "--target-handle=_CHIPNAME.cpu0")
board_runner_args(openocd "--cmd-post-verify" "reset halt")

include(${ZEPHYR_BASE}/boards/common/openocd.board.cmake)
