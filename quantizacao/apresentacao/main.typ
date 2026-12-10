// Apresentação: quantização W8A32 de uma política TD3 no RLtools.
// Compilar da raiz do repositório:
//   typst compile --root . --font-path quantizacao/apresentacao/fonts quantizacao/apresentacao/main.typ
// Os números de resultados são lidos de quantizacao/resultados/*.json e quantizacao/artefatos/*/artefato.json
// (dados.typ). Os poucos números que só existem no diário técnico (quantizacao/w8a32/IMPLEMENTACAO.md) ou no
// README de quantizacao/resultados/deq_row_x_gptq/ estão marcados com a fonte no próprio slide.
// O template está copiado em vendor/ (0.1.1), com uma mudança: a barra superior sempre mostra bolinhas.

#import "vendor/black-angular-frame/black-angular-frame.typ": *
#import "dados.typ": *

#let ESCURO = rgb("#1C1C1C")

#let config = (
  title: "Quantização W8A32 de uma política de RL no RLtools",
  subtitle: "Pesos em int8 por PTQ e o efeito no controle, na latência e na memória (ESP32-S3)",
  authors: "José Gomes Jr e Renilson Almeida",
  institution: "Universidade Federal de Alagoas (UFAL)",
  date: "",
  final-message: "Obrigado!",
  footer-content-3: "Quantização W8A32 de uma política de RL no RLtools",
  logos: (image("assets/ufal-extenso-cor.png", height: 90pt),),
  TOC: true,
)

#show: black-angular-frame.with(config: config)
#set text(lang: "pt", region: "br", size: 13pt)
#set par(justify: false)
#show "Table of Contents": "Sumário"
#show "Section ": "Seção "

// ---- utilidades de layout --------------------------------------------------------------
#let fonte(body) = { v(10pt); align(right, text(size: 9pt, fill: luma(110), body)) }
#let pequeno(body) = text(size: 10pt, body)
#let onde(body) = text(size: 12pt, body)
#let codigo(body) = block(
  fill: luma(246), stroke: luma(215) + 0.5pt, inset: 6pt, radius: 2pt, width: 100%,
  text(size: 9.5pt, body),
)
#let destaque(body) = block(
  fill: luma(238), inset: (x: 8pt, y: 6pt), radius: 2pt, width: 100%, body,
)
#let tabela(..args) = {
  set text(size: 12pt)
  // o template embrulha toda tabela numa figura com a legenda "Table caption."; aqui fica só a tabela
  show figure.where(kind: table): it => it.body
  table(stroke: luma(200) + 0.4pt, inset: (x: 4pt, y: 3pt), ..args)
}
#let th(body) = table.cell(fill: ESCURO, text(fill: white, weight: "bold", body))

// barra horizontal simples (gráficos lidos dos JSON)
#let barra(valor, maximo, largura: 220pt, cor: ESCURO) = box(
  width: largura, height: 9pt,
  place(left + horizon, rect(width: largura * (valor / maximo), height: 9pt, fill: cor)),
)

// =======================================================================================
#new-section("Contexto")

#slide(title: "Pergunta da pesquisa e escopo")[
  _Quais os impactos de quantizar uma política de RL treinada com o RLtools, que só trabalha com
  float?_

  - W8A32: pesos em int8 com uma escala por linha; ativações e bias em float.
  - Quantização pós-treino (PTQ), feita em Python.
  - Medimos controle no simulador, correção do kernel, ciclos e memória na ESP32-S3.

]

#slide(title: "A política e o ambiente")[
  #two-col(left-width: 52%)[
    Ator TD3 `td3_s1_40k` (checkpoint do passo 40 000):
    - MLP 8 → 32 → 32 → 1 (FAST_TANH, FAST_TANH, TANH).
    - 1312 pesos e 65 bias em float32: 5508 B.

    Ambiente `BalancerEnv`: robô de autoequilíbrio simulado.
    - Controle a 200 Hz, episódios de até 5 s.
    - Cai se |θ| > 40° ou |x| > 1 m.
    - Física, estado inicial e empurrões sorteados por episódio.
  ][
    Observação (8): θ estimado, giroscópio, encoder (velocidade e posição) e as 4 últimas ações.

    Ação (1): valor em [−1, 1].

  ]
]

// =======================================================================================
#new-section("Algoritmos e implementação")

#slide(title: "W8A32: o que é quantizado")[
  #two-col(left-width: 55%)[
    Em cada camada densa, com pesos $W$ de OUT linhas e IN colunas:

    $ s_r = max_c |W_(r c)| \/ 127 $
    $ q_(r c) = "clip"("rint"(W_(r c) \/ s_r), -127, 127) $
    $ y_r = "act"(s_r sum_c q_(r c) x_c + b_r) $
  ][
    #onde[
      - $r$: linha, um neurônio de saída; $c$: coluna, uma entrada.
      - $W_(r c)$: peso original, em float32.
      - $s_r$: escala da linha, em float32. É o tamanho de um passo do inteiro.
      - $q_(r c)$: peso quantizado, inteiro em [−127, 127], 1 byte.
      - rint: arredonda ao inteiro mais próximo; clip: limita à faixa.
      - $x_c$: entrada; $b_r$: bias; act: ativação; $y_r$: saída. Todos em float32.
      - O peso usado na conta é $s_r q_(r c) approx W_(r c)$.
    ]
  ]
  #fonte[[LiteRT]; [Jacob 2018, Eq. 1]]
]

#slide(title: "W8A32: quanto ocupa")[
  #let mf = manifesto("float")
  #let mq = manifesto("w8a32_b8_row")
  #tabela(
    columns: (auto, auto, auto),
    th[Parâmetros da política], th[float], th[W8A32],
    [Pesos $W$ (float) ou $q$ (int8)], [1312 × 4 B], [1312 × 1 B],
    [Escalas $s_r$, uma por linha], [não há], [65 × 4 B],
    [Bias $b_r$, sem mudança], [65 × 4 B], [65 × 4 B],
    [Total], [#mf.bytes_parametros B], [#mq.bytes_parametros B],
  )
  #onde[
    - São 65 escalas porque a rede tem 32 + 32 + 1 = 65 neurônios de saída, um por linha.
    - Os totais vêm do `artefato.json` de cada artefato.
  ]
]

#slide(title: "Algoritmo 1: método max (linha de base)")[
  #two-col(left-width: 40%)[
    Esquema de pesos int8 do LiteRT: simétrico, zero-point 0 e uma escala por linha de saída.

    - `row`: cada linha tem sua escala.
    - `tensor`: uma escala para a matriz toda. Uma linha de pesos pequenos herda o passo grande da
      linha maior e usa poucos dos 127 níveis.
  ][
    #codigo[
      ```python
      def quantize(W, gran="row"):
          W = np.asarray(W, dtype=np.float64)
          # m: maior |peso| da linha (ou da matriz)
          m = np.abs(W).max(axis=1) if gran == "row" \
              else np.full(len(W), np.abs(W).max())
          # s: escala; o maior peso vira ±127
          s = np.where(m > 0, m / Q, 1.0)
          s = s.astype(np.float32)
          # q: peso / escala, arredondado e limitado
          q = np.clip(np.rint(W / s.astype(np.float64)[:, None]),
                      -Q, Q).astype(np.int8)
          return q, s
      ```
    ]
    #pequeno[`quantizacao/ptq/w8a32.py`, com `Q = 127`. Comentários acrescentados para o slide.]
  ]
]

#slide(title: "Erro de arredondamento nos pesos")[
  #let r = manifesto("deq_b8_row")
  #let t = manifesto("deq_b8_tensor")
  #let g = manifesto("deq_b8_row_gptq")
  No método max, cada peso erra no máximo meio passo: $|W - s q| <= s\/2$. Aqui $s q$ é o peso
  reconstruído a partir do inteiro.

  #tabela(
    columns: (auto, auto, auto, auto),
    th[Artefato], th[Método], th[Maior erro absoluto], th[Maior erro em passos],
    [`deq_b8_row`], [max, por linha], [#sci(r.erro_pesos.max_abs)], [#fixo(r.erro_pesos.max_rel_escala, 3)],
    [`deq_b8_tensor`], [max, por tensor], [#sci(t.erro_pesos.max_abs)], [#fixo(t.erro_pesos.max_rel_escala, 3)],
    [`deq_b8_row_gptq`], [gptq_bc, por linha], [#sci(g.erro_pesos.max_abs)], [#fixo(g.erro_pesos.max_rel_escala, 2)],
  )
  #onde[
    - Maior erro absoluto: max |W − s·q| entre todos os pesos da rede.
    - Maior erro em passos: o mesmo erro dividido pela escala $s$; 0,5 é meio passo.
  ]

  - O `gptq_bc` passa de 2 passos em alguns pesos para reduzir o erro na saída da camada.
]

#slide(title: "Algoritmo 2: GPTQ, a ideia")[
  Escolhe os pesos quantizados que mais preservam a saída da camada:
  $ min_(hat(W)) ||X W^T - X hat(W)^T||^2 $

  #two-col(left-width: 50%)[
    #onde[
      - $W$: pesos originais; $hat(W) = s q$: pesos quantizados.
      - $X$: entradas da camada na calibração, uma amostra por linha.
      - $X W^T$: saída da camada com os pesos originais.
      - $||dot||^2$: soma dos erros ao quadrado.
    ]
  ][
    #onde[
      - Usa as mesmas escalas $s_r$ do max; muda só a escolha de $q$.
      - Quantiza uma coluna por vez e corrige as colunas seguintes para compensar o erro.
      - A correção usa $H = X^T X$, que mede como as entradas variam juntas.
    ]
  ]
]

#slide(title: "Algoritmo 2: GPTQ, o código")[
  #two-col(left-width: 34%)[
    #onde[
      - `damp`: amortecimento, 1 % da média da diagonal de $H$, para $H$ ter inversa estável.
      - `U`: fator de Cholesky de $H^(-1)$, calculado uma vez.
      - `e`: erro da coluna $c$, pesado por `U`.
      - A última linha empurra esse erro para as colunas ainda não quantizadas.
    ]
  ][
    #codigo[
      ```python
      def gptq(W, X, damp=0.01):
          _, s = quantize(W, "row")        # escalas do max
          s64 = s.astype(np.float64)[:, None]
          H = X.T @ X
          H += damp * np.mean(np.diag(H)) * np.eye(len(H))
          U = np.linalg.cholesky(np.linalg.inv(H)).T
          W = np.asarray(W, dtype=np.float64).copy()
          q = np.zeros(W.shape, dtype=np.int8)
          for c in range(W.shape[1]):      # coluna a coluna
              q[:, c] = np.clip(
                  np.rint(W[:, c] / s64[:, 0]), -Q, Q)
              e = (W[:, c] - s64[:, 0] * q[:, c]) / U[c, c]
              W[:, c + 1:] -= np.outer(e, U[c, c + 1:])
          return q, s
      ```
    ]
    #pequeno[`quantizacao/ptq/w8a32.py`. Comentários acrescentados para o slide.]
  ]
]

#slide(title: "Algoritmo 3: bias correction e calibração")[
  #two-col(left-width: 50%)[
    O erro dos pesos desloca a média da saída. A correção devolve esse deslocamento pelo bias:

    $ b'_r = b_r + sum_c (W_(r c) - s_r q_(r c)) thin E[x_c] $

    #onde[
      - $W_(r c) - s_r q_(r c)$: erro de quantização de cada peso.
      - $E[x_c]$: média da entrada $c$ nos dados de calibração.
      - $b_r$: bias original; $b'_r$: bias corrigido, que vai para o checkpoint.
    ]
  ][
    #codigo[
      ```python
      def bias_correction(W, q, s, b, X):
          return (b + (W.astype(np.float64)
                       - dequantize(q, s))   # W − s·q
                  @ X.mean(axis=0)           # E[x]
                  ).astype(np.float32)
      ```
    ]
    - `gptq_bc` = GPTQ seguido da bias correction.
    - Calibração: 10 passos da política float, seeds 30000 a 30009, separadas da avaliação.
  ]
]

#slide(title: "Do checkpoint ao kernel")[
  #two-col(left-width: 46%)[
    #tabela(
      columns: (auto, auto),
      th[Artefato], th[O que guarda e onde roda],
      [`float`], [política original, kernel float],
      [`deq_*`], [pesos $s q$ já arredondados, guardados em float; kernel float],
      [`w8a32_*`], [$q$ em int8 e $s$ em float32; kernel novo],
    )
    - O `deq` é o oráculo: o kernel int8 tem de reproduzi-lo.
    - Um emissor em Python gera o `checkpoint.h`; no fork do RLtools entraram o tipo
      `QuantizedW8A32` e o kernel.
  ][
    #codigo[
      ```cpp
      T acc = 0;                 // soma da linha, em float
      for(TI i = LAYER_SPEC::INPUT_DIM >> 2; i > 0; i--){
          acc += (T)*q++ * *x++; // q int8 → float, vezes x
          ...                    // 4x, desenrolado
      }
      for(TI i = LAYER_SPEC::INPUT_DIM % 4; i > 0; i--){
          acc += (T)*q++ * *x++;
      }
      acc = acc * *scale++ + *bias++;   // s_r e b_r
      *y++ = activation<...>(acc);
      ```
    ]
    #pequeno[`operations_w8a32.h`: o laço do `opt.h` float com a conversão `(T)q` e a escala por
    linha. Comentários acrescentados para o slide.]
  ]
]

// =======================================================================================
#new-section("Validação e resultados")

#slide(title: "Como os resultados foram medidos")[
  #two-col(left-width: 54%)[
    No host, com o kernel real e as flags do firmware, 100 episódios iguais para todos:
    - Sucesso: chegar aos 5 s sem cair.
    - Retorno: soma das recompensas; cada passo vale 1 menos um custo de ângulo, velocidades,
      posição e esforço.
    - Erro de ação |Δa|: diferença entre a ação do artefato e a da float, nas mesmas observações.
    - Aceite: Δsucesso ≥ −2 p.p. e Δretorno ≥ −2 %.
  ][
    Na ESP32-S3 (240 MHz, Zephyr):
    - Self-test: a saída na placa contra a referência gerada no host.
    - Ciclos: contador de ciclos da CPU (CCOUNT) em volta de uma inferência, N = 1024.
  ]
  #pequeno[p.p. = pontos percentuais. Seeds separadas: avaliação 10000+, referência 20000,
  calibração 30000+.]
]

#slide(title: "Impacto no controle")[
  #let ids = IDS-HOST
  #tabela(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, left),
    th[Artefato], th[Sucesso], th[Δ (p.p.)], th[Retorno], th[Δ (%)], th[|Δa| médio], th[Aceite],
    ..ids.map(id => {
      let h = host(id)
      (
        raw(id),
        fixo(h.v4.success, 2),
        if id == "float" { [base] } else { sinal(d-sucesso(id), 1) },
        fixo(h.v4.return, 1),
        if id == "float" { [base] } else { sinal(d-retorno(id), 2) },
        if id == "float" { [base] } else { sci(h.v3.mean) },
        if id == "float" { [base] } else { veredito(id) },
      )
    }).flatten(),
  )
  #onde[
    - Sucesso: fração dos 100 episódios sem queda. Retorno: média por episódio.
    - Δ: diferença contra a `float`. |Δa| médio: erro médio na ação, que vai de −1 a 1.
  ]
  - Todas as variantes mantêm o sucesso da float, e |Δretorno| fica abaixo de 0,2 %.
  - Cada `w8a32_*` (kernel int8) reproduz o `deq_*` (kernel float) do mesmo método.
]

#slide(title: "max × gptq_bc")[
  #let r = host("deq_b8_row").v3
  #let g = host("deq_b8_row_gptq").v3
  #two-col(left-width: 50%)[
    Erro na ação, nas observações dos 100 episódios:
    #tabela(
      columns: (auto, auto, auto),
      th[], th[|Δa| médio], th[|Δa| máximo],
      [max], [#sci(r.mean)], [#sci(r.max)],
      [gptq_bc], [#sci(g.mean)], [#sci(g.max)],
    )
    O `gptq_bc` erra #fixo(r.mean / g.mean, 1)× menos na média.
  ][
    Malha fechada, 300 episódios, diferença contra a float:
    #tabela(
      columns: (auto, auto, auto),
      th[], th[Δsucesso], th[Δretorno],
      [max], [+0,0 p.p.], [−0,03 %],
      [gptq_bc], [+0,3 p.p.], [+0,06 %],
    )
  ]
]

#slide(title: "Correção numérica do kernel")[
  #tabela(
    columns: (auto, auto, auto),
    th[Teste], th[Critério], th[Resultado],
    [Oráculo no host: `w8a32_*` × `deq`],
    [max |Δ| ≤ 10#super[−5]], [max |Δ| ≤ 4,5 × 10#super[−7]],
    ..IDS-Z2.map(id => {
      let z = z2(id)
      (
        [ESP32-S3: #raw(id)],
        [média |Δ| < 10#super[−5]],
        [média #sci(z.abs_diff)],
      )
    }).flatten(),
  )
  #onde[
    - |Δ|: diferença na ação de saída entre o kernel testado e a referência, para a mesma observação.
    - Oráculo: o kernel int8 contra o `deq` (mesmos pesos, kernel float) no host.
    - ESP32-S3: a política na placa contra a saída calculada no host (32 observações).
  ]
  - O resíduo vem do arredondamento em float32 e do `-ffast-math`.
]

#slide(title: "Latência e memória na ESP32-S3 (240 MHz)")[
  #let f = z2("float")
  #let w = z2("w8a32_b8_row")
  #let g = z2("w8a32_b8_row_gptq")
  #let us(z) = z.ciclos.mediana / z.clock_hz * 1e6
  #let maxc = 13000
  #let maxf = 7000
  #two-col(left-width: 55%)[
    Ciclos de CPU por inferência (mediana de 1024)
    #for (nome, z) in (("float", f), ("w8a32_b8_row", w), ("w8a32_b8_row_gptq", g)) [
      #grid(columns: (110pt, auto), gutter: 4pt, align: horizon,
        text(size: 10pt, raw(nome)),
        [#barra(z.ciclos.mediana, maxc, largura: 120pt) #h(3pt) #text(size: 10pt)[#mil(z.ciclos.mediana)]],
      )
    ]
    #v(6pt)
    Flash da política (pesos, escalas, bias e código)
    #for (nome, z) in (("float", f), ("w8a32_b8_row", w), ("w8a32_b8_row_gptq", g)) [
      #grid(columns: (110pt, auto), gutter: 4pt, align: horizon,
        text(size: 10pt, raw(nome)),
        [#barra(z.flash_politica_b, maxf, largura: 120pt, cor: luma(120)) #h(3pt) #text(size: 10pt)[#mil(z.flash_politica_b) B]],
      )
    ]
  ][
    #tabela(
      columns: (auto, auto),
      th[W8A32 (`row`) contra float], th[],
      [Ciclos], [#sinal(percent(w.ciclos.mediana, f.ciclos.mediana), 1) %],
      [Tempo a 240 MHz], [#fixo(us(f), 1) → #fixo(us(w), 1) µs],
      [Flash da política], [#sinal(percent(w.flash_politica_b, f.flash_politica_b), 1) %],
      [Flash do firmware todo], [#sinal(percent(w.flash_total_b, f.flash_total_b), 1) %],
      [RAM da política], [#f.ram_politica_b → #w.ram_politica_b B],
    )
    #pequeno[A inferência W8A32 ocupa #fixo(us(w) / 5000 * 100, 1) % do passo de controle de 5 ms.]
  ]
]

// =======================================================================================
#new-section("Discussão")

#slide(title: "Leitura dos resultados")[
  #let f = z2("float")
  #let w = z2("w8a32_b8_row")
  - Controle: igual ao da float, dentro do ruído (1 p.p.); Ferraro et al. veem a PTQ empatar com a float.
  - Latência: #fixo(percent(w.ciclos.mediana, f.ciclos.mediana), 1) % mais lento, pela conversão
    int8 → float de cada peso, sem SIMD.
  - Memória: flash da política à metade.
  - Método: o `gptq_bc` aproxima melhor a ação, mas o controle fica igual ao do max.
]


#slide(title: "Referências")[
  #set text(size: 9pt)
  #set par(justify: false)
  - [LiteRT] Google. _LiteRT 8-bit quantization specification._ ai.google.dev/edge/litert/models/quantization_spec (acesso em 18/11/2026).
  - [Jacob 2018] B. Jacob et al. _Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference._ CVPR 2018. arXiv:1712.05877.
  - [Frantar 2023] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. _GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers._ ICLR 2023. arXiv:2210.17323.
  - [Nagel 2019] M. Nagel, M. van Baalen, T. Blankevoort, M. Welling. _Data-Free Quantization Through Weight Equalization and Bias Correction._ ICCV 2019.
  - [Krishnan 2022] S. Krishnan et al. _QuaRL: Quantization for Fast and Environmentally Sustainable Reinforcement Learning._ TMLR, 2022.
  - [Ferraro 2022] S. Ferraro et al. _Computational Optimization of Image-Based Reinforcement Learning for Robotics._ Sensors 22(19):7382, 2022.
]

#final-slide
