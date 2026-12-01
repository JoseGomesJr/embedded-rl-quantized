import glob
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
RESULTS_DIR = os.path.join(ROOT, "quantizacao", "resultados")
OUTPUT = os.path.join(ROOT, "quantizacao", "RESULTADOS.md")

ARTIFACTS_ORDER = ["float", "deq_b8_row", "deq_b8_tensor", "deq_b8_row_gptq", "w8a32_b8_row", "w8a32_b8_row_gptq"]
EPISODES = 100
EPISODES_GRAY = 300
LIMIT_FAIL = -2
LIMIT_GRAY = -1

VERDICT_PASS = "passa"
VERDICT_FAIL = "reprova"
VERDICT_GRAY = "zona cinzenta: repetir com 300 episódios"

CONTROL_STEP_US = 5000

class RESULTS_CREATOR:
    def __init__(self):
        self.text = ""
        self.host = {}
        self.z2 = {}

    def read_results(self):
        # self.host[episodes][id] and self.z2[id].
        for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.host.json"))):
            with open(path) as file:
                result = json.load(file)
            episodes = result["v4"]["episodes"]
            if episodes not in self.host:
                self.host[episodes] = {}
            self.host[episodes][result["id"]] = result

        for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.z2.json"))):
            with open(path) as file:
                result = json.load(file)
            self.z2[result["id"]] = result

    def add_line(self, line):
        self.text += line + "\n"

    def number(self, value, fmt):
        if value is None:
            return "—"
        return format(value, fmt).replace(".", ",")

    def sort_ids(self, results):
        ids = []
        for artifact in ARTIFACTS_ORDER:
            if artifact in results:
                ids.append(artifact)
        return ids

    def get_fork(self):
        command = ["git", "-C", os.path.join(ROOT, "rl-tools"), "rev-parse", "--short=12", "HEAD"]
        result = subprocess.run(command, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else "?"

    def percent(self, value, base):
        return (value - base) / abs(base) * 100

    def deltas(self, results, artifact):
        # Success in percentage points and return in percent, against float.
        v4 = results[artifact]["v4"]
        base = results["float"]["v4"]
        delta_success = (v4["success"] - base["success"]) * 100
        delta_return = self.percent(v4["return"], base["return"])
        return delta_success, delta_return

    def verdict(self, delta_success, delta_return):
        # 0.96 - 0.98 is -2.0000000000000018 in floating point.
        delta_success = round(delta_success, 6)
        delta_return = round(delta_return, 6)
        if delta_success < LIMIT_FAIL or delta_return < LIMIT_FAIL:
            return VERDICT_FAIL
        if delta_success < LIMIT_GRAY:
            return VERDICT_GRAY
        return VERDICT_PASS

    def verdict_s3(self, artifact):
        # In the gray zone, 300 episodes decide (if they were already executed).
        delta_success, delta_return = self.deltas(self.host[EPISODES], artifact)
        status = self.verdict(delta_success, delta_return)
        results = self.host.get(EPISODES_GRAY, {})
        if status == VERDICT_GRAY and artifact in results and "float" in results:
            delta_success, delta_return = self.deltas(results, artifact)
            status = self.verdict(delta_success, delta_return)
            status = VERDICT_FAIL if status == VERDICT_FAIL else VERDICT_PASS
            status += " (300 episódios)"
        return status

    def create_method(self):
        self.add_line("# Resultados W8A32\n")
        self.add_line("> Gerado por `quantizacao/validacao/resultados.py` a partir de `quantizacao/resultados/*.json`.")
        self.add_line("> Não edite à mão.\n")
        self.add_line("## Método\n")
        self.add_line("- **Controle (V4):** `evaluate.evaluate` do `sim/balancer`, `randomize=True`, `disturbances=True`, "
                      "seeds de avaliação 10000+ (contrato §8).")
        self.add_line("- **V3:** obs registradas nos rollouts da política `float` nas mesmas seeds; |Δa| = |ação do artefato "
                      "− ação da float| nessas obs.")
        self.add_line("- **Inferência no host:** kernel real do RLtools via `CheckpointPolicy(..., arm_opt=True)` = "
                      "`g++ -O3 -ffast-math -DHOST_ARM_OPT` + o `define` do manifesto (as flags do firmware).")
        self.add_line(f"- **Fork do RLtools:** `{self.get_fork()}`.")
        self.add_line("- **Δ:** contra o `float` com o mesmo número de episódios. S3: Δsucesso ≥ −2 p.p. e Δretorno ≥ −2 % "
                      "(piso de ruído 1 p.p.; entre 1 e 2 p.p., 300 episódios).")
        self.add_line("- **Placa (Z2):** ESP32-S3 DevKitC-1U a 240 MHz.")
        self.add_line("- **Ciclos (Z2):** `timing_counter_get` do Zephyr (CCOUNT no ESP32-S3, DWT no STM32) em volta de um "
                      "`rlt::evaluate`, IRQs desligadas, N = 1024 execuções medidas, depois de 100 de aquecimento "
                      "descartadas; valores brutos. `-O3 -ffast-math`.")
        self.add_line("- **Memória (Z2):** *política* = pesos, escalas, bias, código da inferência e buffers (sem o gabarito, "
                      "o self-test e a `tanhf` da libc); *total* = `rom_report`/`ram_report`, sem as seções `*dummy` do ESP32.")

    def create_control_table(self, episodes):
        results = self.host[episodes]
        seed = min(result["v4"]["seed0"] for result in results.values())
        self.add_line(f"\n### Controle (host, V4 + V3) — {episodes} episódios, seeds {seed}+\n")
        self.add_line("| id | sucesso | Δsucesso (p.p.) | retorno | Δretorno (%) | RMS θ (°) | \\|x\\| final (m) "
                      "| \\|a\\| médio | V3 \\|Δa\\| média | V3 máx | V3 P99 |")
        self.add_line("|---|---|---|---|---|---|---|---|---|---|---|")
        for artifact in self.sort_ids(results):
            v4 = results[artifact]["v4"]
            v3 = results[artifact]["v3"]
            delta_success = None
            delta_return = None
            if artifact != "float" and "float" in results:
                delta_success, delta_return = self.deltas(results, artifact)
            line  = f"| `{artifact}` "
            line += f"| {self.number(v4['success'], '.2f')} | {self.number(delta_success, '+.1f')} "
            line += f"| {self.number(v4['return'], '.1f')} | {self.number(delta_return, '+.2f')} "
            line += f"| {self.number(v4['rms_theta_deg'], '.2f')} | {self.number(v4['final_abs_x'], '.3f')} "
            line += f"| {self.number(v4['mean_abs_a'], '.3f')} | {self.number(v3['mean'], '.2e')} "
            line += f"| {self.number(v3['max'], '.2e')} | {self.number(v3['p99'], '.2e')} |"
            self.add_line(line)

    def create_control_analysis(self):
        results = self.host.get(EPISODES, {})
        deqs = []
        for artifact in self.sort_ids(results):
            if artifact.startswith("deq_"):
                deqs.append(artifact)
        if "float" not in results or len(deqs) == 0:
            return

        self.add_line("\n### Análise do controle (#8, 100 episódios)\n")
        self.add_line("Critério S3 (contrato §8): Δsucesso ≥ −2 p.p. e Δretorno ≥ −2 %; entre −1 e −2 p.p., repetir com "
                      "300 episódios. O S3 decide sobre o `deq_b8_row`; as demais variantes usam o mesmo critério como "
                      "referência.\n")
        self.add_line("| id | Δsucesso (p.p.) | Δretorno (%) | veredito |")
        self.add_line("|---|---|---|---|")
        for artifact in deqs:
            delta_success, delta_return = self.deltas(results, artifact)
            self.add_line(f"| `{artifact}` | {self.number(delta_success, '+.1f')} | {self.number(delta_return, '+.2f')} "
                          f"| {self.verdict_s3(artifact)} |")
        if "deq_b8_row" in deqs:
            self.add_line(f"\n**S3 (`deq_b8_row`): {self.verdict_s3('deq_b8_row')}.**")
        if "deq_b8_row" in deqs and "deq_b8_row_gptq" in deqs:
            self.create_gptq_table(results, "deq_b8_row", "deq_b8_row_gptq")

    def create_gptq_table(self, results, artifact_max, artifact_gptq):
        max_success, max_return = self.deltas(results, artifact_max)
        gptq_success, gptq_return = self.deltas(results, artifact_gptq)
        v3_max = results[artifact_max]["v3"]
        v3_gptq = results[artifact_gptq]["v3"]
        self.add_line("\n#### `gptq_bc` × `max` (mesma granularidade e bits)\n")
        self.add_line("| par | \\|Δsucesso\\| max → gptq (p.p.) | \\|Δretorno\\| max → gptq (%) "
                      "| V3 média max → gptq | V3 P99 max → gptq | V3 média: redução |")
        self.add_line("|---|---|---|---|---|---|")
        line  = f"| `{artifact_max}` → `{artifact_gptq}` "
        line += f"| {self.number(abs(max_success), '.1f')} → {self.number(abs(gptq_success), '.1f')} "
        line += f"| {self.number(abs(max_return), '.2f')} → {self.number(abs(gptq_return), '.2f')} "
        line += f"| {self.number(v3_max['mean'], '.2e')} → {self.number(v3_gptq['mean'], '.2e')} "
        line += f"| {self.number(v3_max['p99'], '.2e')} → {self.number(v3_gptq['p99'], '.2e')} "
        line += f"| {self.number(v3_max['mean'] / v3_gptq['mean'], '.1f')}× |"
        self.add_line(line)

    def create_board_table(self):
        if len(self.z2) == 0:
            return

        self.add_line("\n### Alvo (Z2): ciclos, memória e self-test\n")
        self.add_line("| id | clock (MHz) | ciclos mediana | mín | máx | P99 | desvio | N | flash política (B) "
                      "| RAM política (B) | flash total (B) | RAM total (B) | self-test média \\|Δ\\| | máx \\|Δ\\| |")
        self.add_line("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for artifact in self.sort_ids(self.z2):
            result = self.z2[artifact]
            cycles = result["ciclos"]
            line  = f"| `{artifact}` | {result['clock_hz'] / 1e6:g} "
            line += f"| {cycles['mediana']} | {cycles['min']} | {cycles['max']} | {cycles['p99']} "
            line += f"| {self.number(cycles['desvio'], '.1f')} | {cycles['n']} "
            line += f"| {result['flash_politica_b']} | {result['ram_politica_b']} "
            line += f"| {result['flash_total_b']} | {result['ram_total_b']} "
            line += f"| {self.number(result['abs_diff'], '.2e')} | {self.number(result['max_abs_diff'], '.2e')} |"
            self.add_line(line)

    def impact_row(self, name, values, fmt, unit = None):
        # The first value is always float, the others are compared with it.
        base = values[0]
        line = f"| {name} | {self.number(base, fmt)} "
        for value in values[1:]:
            line += f"| {self.number(value, fmt)} "
            if unit == "%":
                line += f"({self.number(self.percent(value, base), '+.1f')} %) "
            elif unit == "p.p.":
                line += f"({self.number((value - base) * 100, '+.1f')} p.p.) "
        self.add_line(line + "|")

    def create_impact_table(self):
        host = self.host.get(EPISODES, {})
        ids = []
        for artifact in self.sort_ids(self.z2):
            if artifact.startswith("w8a32_") and artifact in host:
                ids.append(artifact)
        if "float" not in host or "float" not in self.z2 or len(ids) == 0:
            return
        ids.insert(0, "float")

        success, returns, v3, cycles, time_us, jitter = [], [], [], [], [], []
        policy_flash, policy_ram, total_flash, total_ram = [], [], [], []
        header = "| medida "
        for artifact in ids:
            board = self.z2[artifact]
            header += f"| `{artifact}` "
            success.append(host[artifact]["v4"]["success"])
            returns.append(host[artifact]["v4"]["return"])
            v3.append(host[artifact]["v3"]["mean"])
            cycles.append(board["ciclos"]["mediana"])
            time_us.append(board["ciclos"]["mediana"] / board["clock_hz"] * 1e6)
            jitter.append(board["ciclos"]["max"] - board["ciclos"]["min"])
            policy_flash.append(board["flash_politica_b"])
            policy_ram.append(board["ram_politica_b"])
            total_flash.append(board["flash_total_b"])
            total_ram.append(board["ram_total_b"])

        self.add_line("\n### Impactos: float × W8A32 (#12)\n")
        self.add_line(header + "|")
        self.add_line("|---" * (len(ids) + 1) + "|")
        self.impact_row("sucesso", success, ".2f", "p.p.")
        self.impact_row("retorno", returns, ".1f", "%")
        self.impact_row("V3 \\|Δa\\| média", v3, ".2e")
        self.impact_row("ciclos (mediana)", cycles, "d", "%")
        self.impact_row("tempo (µs)", time_us, ".1f", "%")
        self.impact_row("jitter máx − mín (ciclos)", jitter, "d")
        self.impact_row("flash política (B)", policy_flash, "d", "%")
        self.impact_row("RAM política (B)", policy_ram, "d", "%")
        self.impact_row("flash total (B)", total_flash, "d", "%")
        self.impact_row("RAM total (B)", total_ram, "d", "%")

        share = self.number(policy_flash[0] / total_flash[0] * 100, ".1f")
        saving_policy = self.number(self.percent(policy_flash[1], policy_flash[0]), "+.1f")
        saving_total = self.number(self.percent(total_flash[1], total_flash[0]), "+.1f")
        step = self.number(time_us[1] / CONTROL_STEP_US * 100, ".1f")
        self.add_line(f"\n**Leitura (#10).** Modelo pequeno: a política float ocupa {share} % da flash do firmware, então a "
                      f"economia da política ({saving_policy} %) vira {saving_total} % no total. O TFLite Micro (David et "
                      "al., MLSys 2021, §5.2) mostra cautela parecida para a latência: em modelo pequeno, o kernel pesa "
                      "menos. Os ciclos são só da inferência, sem a inicialização, como no TFLM. "
                      f"No `{ids[1]}`, a inferência leva {self.number(time_us[1], '.1f')} µs, {step} % do passo de 5 ms do "
                      "simulador.")

    def create(self):
        self.read_results()
        self.create_method()
        for episodes in sorted(self.host):
            self.create_control_table(episodes)
        self.create_control_analysis()
        self.create_board_table()
        self.create_impact_table()
        with open(OUTPUT, "w") as file:
            file.write(self.text)
        print(f"  -> {os.path.relpath(OUTPUT, ROOT)}")


if __name__ == "__main__":
    RESULTS_CREATOR().create()
