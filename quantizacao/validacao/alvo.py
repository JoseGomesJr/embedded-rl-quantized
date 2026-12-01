import argparse
import json
import os
import subprocess

from controle import RESULTS_DIR, read_manifest
from resultados import RESULTS_CREATOR

#Policy sections in the linker map: weights, inference code and its constants
FLASH_SECTIONS = (".rodata._ZN6policy", ".text.policy_evaluate", ".literal.policy_evaluate")
RAM_SECTIONS = (".bss.", ".data.")

class BOARD_RESULT:
    def __init__(self, artifact_id, build, log):
        self.artifact_id = artifact_id
        self.build = build
        self.log = log
        self.fields = {}

    def read_log(self):
        # Serial lines are "name : value".
        with open(self.log, errors="replace") as file:
            for line in file:
                name, separator, value = line.partition(":")
                if separator != "" and value.strip() != "":
                    self.fields[name.strip()] = value.split()
        if self.fields["artifact"][0] != self.artifact_id:
            raise SystemExit(f"{self.log}: é do artefato {self.fields['artifact'][0]}, não do {self.artifact_id}")
        if self.fields["result"][0] != "PASS":
            raise SystemExit(f"{self.log}: self-test não passou")

    def get_int(self, name, position = 0):
        return int(self.fields[name][position])

    def get_float(self, name):
        return float(self.fields[name][0])

    def policy_sizes(self):
        # Long section names put the rest of the line in the next one.
        flash = 0
        ram = 0
        section = ""
        with open(os.path.join(self.build, "zephyr", "zephyr.map")) as file:
            for line in file:
                fields = line.split()
                if len(fields) == 1 and fields[0].startswith("."):
                    section = fields[0]
                    continue
                if len(fields) == 4:
                    section = fields[0]
                    fields = fields[1:]
                # Address zero: section discarded by the linker.
                if len(fields) == 3 and "policy.cpp.obj" in fields[2] and int(fields[0], 16) != 0:
                    if section.startswith(FLASH_SECTIONS):
                        flash += int(fields[1], 16)
                    elif section.startswith(RAM_SECTIONS):
                        ram += int(fields[1], 16)
                section = ""
        return flash, ram

    def dummy_size(self):
        # ESP32 reserves addresses with *dummy sections, they do not use memory.
        elf = os.path.join(self.build, "zephyr", "zephyr.elf")
        output = subprocess.run(["readelf", "-SW", elf], capture_output=True, text=True, check=True).stdout
        size = 0
        for line in output.splitlines():
            fields = line.partition("]")[2].split()
            if len(fields) > 4 and fields[0].endswith("dummy") and fields[1] == "NOBITS":
                size += int(fields[4], 16)
        return size

    def total_size(self, report):
        with open(os.path.join(self.build, report)) as file:
            return json.load(file)["total_size"]

    def create(self):
        self.read_log()
        policy_flash, policy_ram = self.policy_sizes()
        result = {
            "id": self.artifact_id,
            "clock_hz": self.get_int("clock_hz"),
            "ciclos": {
                "mediana": self.get_int("mediana"),
                "min": self.get_int("min"),
                "max": self.get_int("max"),
                "p99": self.get_int("p99"),
                "desvio": self.get_float("desvio"),
                "n": self.get_int("n / descartadas", 0),
                "descartadas": self.get_int("n / descartadas", 2),
            },
            "abs_diff": self.get_float("abs_diff"),
            "max_abs_diff": self.get_float("max |diff|"),
            "flash_politica_b": policy_flash,
            "ram_politica_b": policy_ram,
            "flash_total_b": self.total_size("rom.json"),
            "ram_total_b": self.total_size("ram.json") - self.dummy_size(),
        }
        with open(os.path.join(RESULTS_DIR, f"{self.artifact_id}.z2.json"), "w") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
        print(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Medição na placa de um artefato de política (#10)")
    ap.add_argument("artifact", help="diretório quantizacao/artefatos/<id>")
    ap.add_argument("--build", required=True, help="diretório do west build, com rom_report e ram_report já rodados")
    ap.add_argument("--log", required=True, help="saída da serial da placa")
    args = ap.parse_args()

    manifest = read_manifest(args.artifact)
    BOARD_RESULT(manifest["id"], args.build, args.log).create()
    RESULTS_CREATOR().create()


if __name__ == "__main__":
    main()
