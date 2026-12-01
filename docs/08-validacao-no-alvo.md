# 8. O que a validação no alvo prova (e o que não prova)

O self-test passou na WeAct MiniSTM32H743 com `abs_diff = 3,496042e-07`. Este documento
lê esse número: o que ele mede, como se compara ao host **com a mesma política**, o que
fica de fora, e o que fazer em seguida.

## 8.1 O que o self-test mede, exatamente

`app/src/policy.cpp` avalia o ator sobre o par de referência gravado no
`checkpoint.h` durante o treino e devolve

```
abs_diff = Σ |y_esperado - y_obtido| / SPEC::SIZE
```

Quatro propriedades desse teste que mudam como o resultado deve ser lido:

| Propriedade | Valor | Consequência |
|---|---|---|
| Tamanho do par | `input [1,13,3]`, `output [1,13,1]` | 13 vetores sorteados de N(0,1) por `randn` no export (`save_code` em `rl/loop/steps/checkpoint/operations_cpu.h`) — não são observações reais (há `cos θ`/`sin θ` fora de [−1,1]) nem cobertura do espaço de observação |
| Arquitetura | `standardize → MLP [32,32] → unconditional stddev` | **stateless**: o erro não se acumula entre inferências (uma GRU acumularia) |
| Modo | `Mode<Evaluation<>>` | determinístico, sem ruído de exploração — repetir dá bit a bit o mesmo |
| Métrica | **média** de `\|diff\|` | um único elemento ruim se dilui em 13; o firmware não calcula o máximo |

## 8.2 O baseline não é zero — e não deveria ser

A referência `checkpoint::example::output` foi produzida pelo código de **treino**. O
self-test recomputa a mesma coisa por outro caminho (outros buffers, `CHANGE_BATCH_SIZE`
diferente, outra ordem de acumulação nas somas da camada densa). Em float32 isso basta
para divergir na última casa. Por isso o `abs_diff` é ~1e-7 **até no host**, e nunca 0.

Consequência direta: os `3,5e-07` do alvo **não** são "o erro que o Cortex-M7
introduziu". São a distância até a referência de treino, e a maior parte dela já existe
no host.

## 8.3 Os quatro pontos, com a mesma política

Todas as medições abaixo usam o mesmo `app/src/checkpoint.h` — byte-idêntico
(md5 `cd0ba139`) a
`example/experiments/2026-09-05_20-53-51/.../steps/000000000000970/checkpoint.h`, que é
o que está gravado na placa. O verificador de host é
[`host-selftest/main.cpp`](../host-selftest/main.cpp), que
`#include`-a esse mesmo arquivo (não uma cópia).

| # | Onde | Kernel denso | Flags | `abs_diff` | ULP |
|---|---|---|---|---|---|
| 1 | host x86-64 | `operations_cpu` | `-O3` | 3,794065e-07 | 1,06 |
| 2 | host x86-64 | `operations_cpu` | `-O3 -ffast-math` | 3,117782e-07 | 0,87 |
| 3 | host x86-64 | `operations_arm/opt` | `-O3 -ffast-math` | 2,235174e-07 | 0,62 |
| 4 | **alvo M7** | `operations_arm/opt` | `-O3 -ffast-math` | **3,496042e-07** | **0,97** |

ULP é o erro relativo dividido por `eps(float32) = 1,1920929e-07`, tomando o |y| médio
das 13 saídas de referência (3,011319).

Três leituras:

- **Tudo cabe numa faixa de 0,62 a 1,06 ULP.** A dispersão entre as quatro
  configurações é menor que 1 ULP: são ruídos de arredondamento, não efeitos
  sistemáticos. Nenhuma delas está "errada".
- **O alvo não é o pior; é o segundo melhor.** O M7 (0,97 ULP) fica *mais perto* da
  referência de treino que o host baseline (1,06 ULP). Trocar de arquitetura não degradou
  nada.
- **A troca de flags pesa mais que a troca de máquina.** De 1 para 2 (só
  `-ffast-math`, mesma máquina, mesmo kernel) o erro cai 18%. De 3 para 4 (mesmo kernel,
  mesmas flags, só x86-64 → Cortex-M7) ele muda 0,35 ULP, provavelmente por contração em
  FMA: o M7 tem `VFMA` de precisão simples e arredonda uma vez onde o x86 arredonda duas.

**O que isso estabelece:** o caminho de inferência embarcado está numericamente correto.
Uma camada trocada, um peso mal exportado, um problema de endianness ou de layout de
tensor produziriam erro de ordens de grandeza, não de frações de ULP. A margem até o
limiar de aceite (`1e-5`) é de **29×**.

**O que isso não estabelece:** nada além destes 13 pontos. Ver §8.5.

### Reproduzindo

```bash
cd embedded-rl-quantized   # raiz do repositório
g++ -std=c++17 -O3                      -I rl-tools/include -I quantizacao/artefatos/float host-selftest/main.cpp -o hs
g++ -std=c++17 -O3 -ffast-math          -I rl-tools/include -I quantizacao/artefatos/float host-selftest/main.cpp -o hs_fastmath
g++ -std=c++17 -O3 -ffast-math -DHOST_ARM_OPT -I rl-tools/include -I quantizacao/artefatos/float host-selftest/main.cpp -o hs_armopt
```

`-DHOST_ARM_OPT` troca a camada densa pela mesma do firmware (`devices::arm::OPT` +
`operations_arm/opt.h`). Esse kernel é aritmética de ponteiro portável, então compila em
x86-64 — é o que permite isolar a ISA de todo o resto (linha 3 vs. linha 4 da tabela).

O verificador imprime o `checkpoint::meta::name`; confira que é o run `20-53-51` antes de
comparar com o número do alvo. Ele também reporta o **máximo** `|diff|`, que o firmware
não calcula: no host baseline é 1,430511e-06 no elemento 7 — 3,8× a média. É a métrica
que denuncia um único elemento ruim.

## 8.4 Correção de proveniência

O `3.79406e-07` que a [doc 05](https://github.com/JoseGomesJr/embedded-rl/blob/main/docs/05-exportacao-do-modelo.md) traz está **certo como
número** — é exatamente o valor de host desta política (linha 1 da tabela). O que estava
errado era o rótulo: a doc atribuía a medição ao run `experiments/2026-09-05_19-55-24/`,
diretório que não existe no workspace (há apenas `19-11-02`, `19-18-08`, `19-35-22`,
`20-08-31`, `20-53-51`). Corrigido lá.

## 8.5 O que este resultado não prova

| Não coberto | Por quê | Onde fica |
|---|---|---|
| Cobertura do espaço de observação | 13 pontos aleatórios N(0,1), sem relação com a distribuição de treino; nada sistemático nos extremos | §8.6, item 1 |
| Latência e pior caso | a app não instrumenta tempo; os 20–30 µs da [doc 06 §6.11](06-zephyr-integracao.md#611-particularidades-da-ministm32h743) são estimativa do paper | §8.6, item 2 |
| Pior caso elemento a elemento | o firmware só reporta a média | §8.6, item 1 |
| Malha de controle | não há thread periódica, aquisição de observação nem atuador — é o passo 8 da doc 06, ainda não implementado | §8.6, item 3 |
| `FPU_SHARING` com múltiplas threads | hoje só `main()` usa ponto flutuante | §8.6, item 3 |
| Comportamento com política recorrente | esta é MLP, stateless; uma GRU exigiria `reset()` e acumularia estado | [doc 07](07-desempenho-e-troubleshooting.md) |

## 8.6 Próximos passos

Ordenados por (custo × o que desbloqueiam).

**1. Conjunto de teste ampliado.** Gerar no host um `testset.h` com N observações
cobrindo a faixa de cada dimensão (incluindo extremos e fora da distribuição) e as saídas
de referência calculadas com o mesmo `checkpoint.h`; o firmware passa a reportar média
**e máximo** sobre esse conjunto. Troca "bate em 13 pontos aleatórios" por "bate no
domínio". Aproveita `host-selftest/main.cpp`, que já carrega a política e já calcula o
máximo. Exige rebuild e regravar.

**2. Latência e WCET.** `k_cycle_get_32()` em volta do `evaluate`, descartando as
primeiras iterações por causa da I/D-cache do M7, reportando média e máximo sobre algumas
milhares de chamadas. Fecha o único número que a doc 07 ainda tira do paper. Sem isso não
dá para dimensionar o período da malha. Exige rebuild e regravar.

**3. Thread de controle (passo 8 da doc 06).** Período fixo, prioridade definida,
`CONFIG_FPU_SHARING=y`, verificação de `status.OK` a cada iteração e caminho de fallback
seguro. Depende de (2) para escolher o período com folga sobre o pior caso.

**4. Fechar a malha.** Aquisição da observação na mesma ordem, unidade e escala do treino;
desnormalização da ação de `[-1,1]` para a faixa do atuador com a mesma fórmula do
`step()` do ambiente. O checklist da [doc 07 §7.5](07-desempenho-e-troubleshooting.md)
cobre os erros clássicos daqui em diante.
