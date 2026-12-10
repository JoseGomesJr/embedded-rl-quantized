// Dados da apresentação: tudo lido dos resultados e manifestos do repositório.
// Compilar com --root na raiz do repo (ver README.md desta pasta).

#let RES = "../resultados/"
#let ART = "../artefatos/"

#let host(id) = json(RES + id + ".host.json")
#let z2(id) = json(RES + id + ".z2.json")
#let manifesto(id) = json(ART + id + "/artefato.json")

#let IDS-HOST = ("float", "deq_b8_row", "deq_b8_tensor", "deq_b8_row_gptq", "w8a32_b8_row", "w8a32_b8_row_gptq")
#let IDS-Z2 = ("float", "w8a32_b8_row", "w8a32_b8_row_gptq")

// --- mesmas fórmulas de quantizacao/validacao/resultados.py ---------------------------
// deltas(): sucesso em p.p. e retorno em %, contra o float
#let d-sucesso(id) = (host(id).v4.success - host("float").v4.success) * 100
#let percent(v, base) = (v - base) / calc.abs(base) * 100
#let d-retorno(id) = percent(host(id).v4.return, host("float").v4.return)
// verdict(): LIMIT_FAIL = -2, LIMIT_GRAY = -1 (arredonda em 6 casas, como o script)
#let veredito(id) = {
  let ds = calc.round(d-sucesso(id), digits: 6)
  let dr = calc.round(d-retorno(id), digits: 6)
  if ds < -2 or dr < -2 { "reprova" } else if ds < -1 { "zona cinzenta" } else { "passa" }
}

// --- formatação pt-BR -----------------------------------------------------------------
#let fixo(x, d) = {
  let r = calc.round(x, digits: d)
  let neg = r < 0
  let a = calc.abs(r)
  let inteiro = calc.floor(a)
  let s = str(inteiro)
  if d > 0 {
    let frac = calc.round((a - inteiro) * calc.pow(10, d))
    if frac >= calc.pow(10, d) { s = str(inteiro + 1); frac = 0 }
    let fs = str(int(frac))
    while fs.len() < d { fs = "0" + fs }
    s = s + "," + fs
  }
  if neg and r != 0 { "−" + s } else { s }
}
#let sinal(x, d) = if calc.round(x, digits: d) > 0 { "+" + fixo(x, d) } else if calc.round(x, digits: d) == 0 { "+" + fixo(0, d) } else { fixo(x, d) }
// notação científica: 2,61 × 10⁻³
#let sci(x, d: 2) = {
  if x == 0 { return $0$ }
  let e = calc.floor(calc.log(calc.abs(x), base: 10))
  let m = x / calc.pow(10.0, e)
  if calc.round(calc.abs(m), digits: d) >= 10 { e = e + 1; m = x / calc.pow(10.0, e) }
  $#fixo(m, d) times 10^(#str(e))$
}
#let mil(n) = {
  // 11086 -> 11 086
  let s = str(int(n))
  let out = ""
  let i = 0
  for c in s.rev().clusters() {
    if i > 0 and calc.rem(i, 3) == 0 { out = " " + out }
    out = c + out
    i += 1
  }
  out
}
