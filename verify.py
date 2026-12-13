"""Replay the recorded evidence offline. No weights, credentials or GPU required."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "the_tell" / "scripts"


def run(path, *args):
    command = [sys.executable, str(path), *args]
    output = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE)
    if output.returncode:
        print(output.stdout, file=sys.stderr)
        output.check_returncode()
    return output.stdout.strip()


def main():
    print(run(SCRIPTS / "check_opening.py"))
    observed = json.loads(run("audit/replay.py", "."))
    expected = json.loads((ROOT / "audit/totals.json").read_text())
    if observed != expected:
        raise ValueError("Replayed label counts or uncertainty intervals differ")
    cells = observed["distinct"]
    print("Distinct bids:", sum(cells.values()), "| Flags removed:",
          cells["flagged_likely"], "| Flags added:", cells["unflagged_unlikely"])
    for cap in (512, 4096):
        flags = ["--verify"] + (["--long"] if cap == 4096 else [])
        run(SCRIPTS / "eval_bounded.py", *flags)
        summary = ROOT / f"the_tell/results/bounded/{cap}/summary.json"
        point = json.loads(summary.read_text())["points"][0]
        print(f"{cap} tokens, seed 42: base {point['base']['correct']}/72, "
              f"trained {point['trained']['correct']}/72")
    print(run("audit/raises.py", ".").splitlines()[-1])
    print(run(SCRIPTS / "check_history.py"))
    print(run(SCRIPTS / "check_steering.py"))
    run(SCRIPTS / "check_shortcuts.py")
    print("All replay checks passed.")


if __name__ == "__main__":
    main()
