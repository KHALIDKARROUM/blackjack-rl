"""Run the project with one command.

    python run.py        train the agent, then play against it in your browser
    python run.py all    also run the checks and all the experiments, and draw every chart

If the libraries are missing, they are installed in the .venv folder of this
project, so nothing else on your computer changes.
"""
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
VENV_PYTHON = FOLDER / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PAGE = FOLDER / "web" / "index.html"

TRAIN = ["train.py"]
EVERYTHING = [["test_blackjack.py"], ["baseline.py"], TRAIN, ["experiments.py"],
              ["compare.py", "always"], ["compare.py", "first"], ["compare.py", "double"],
              ["fading.py"], ["counting.py"], ["counting.py", "6"], ["network.py"],
              ["deep.py"], ["betting.py"]]


def run(*command, advice=""):
    """Run a command in the project's folder, and stop here if it fails."""
    command = [str(part) for part in command]
    if subprocess.run(command, cwd=FOLDER).returncode != 0:
        sys.exit(f"\nThis step did not work: {' '.join(command[1:])}\n{advice}")


def has_libraries(python):
    # -P is for safety: without it, a file called numpy.py in the folder you are in
    # would be run instead of the real library
    test = [str(python), "-P", "-c", "import matplotlib, numba, numpy"]
    return Path(python).exists() and subprocess.run(test, capture_output=True).returncode == 0


def find_python():
    """A Python that has the libraries: this one, or the project's own, made if needed."""
    if has_libraries(sys.executable):
        return sys.executable
    if not has_libraries(VENV_PYTHON):
        print("Installing the libraries in the .venv folder, only this time.", flush=True)
        if not VENV_PYTHON.exists():
            run(sys.executable, "-P", "-m", "venv", ".venv")
        run(VENV_PYTHON, "-P", "-m", "pip", "install", "--disable-pip-version-check",
            "-r", "requirements.txt",
            advice="Check your internet connection, then run the same command again.")
    return VENV_PYTHON


if __name__ == "__main__":
    if sys.version_info < (3, 11):
        sys.exit("This project needs Python 3.11 or later: https://www.python.org/downloads/")
    if sys.argv[1:] not in ([], ["all"]):
        sys.exit(__doc__)

    python = find_python()
    steps = EVERYTHING if sys.argv[1:] else [TRAIN]
    for number, step in enumerate(steps, 1):
        print(f"\n=== {number}/{len(steps)}  {' '.join(step)}", flush=True)
        start = time.perf_counter()
        run(python, *step)
        print(f"({time.perf_counter() - start:.0f} seconds)")

    print(f"\nYour turn to play. If the game does not open by itself, open this file:\n{PAGE}")
    webbrowser.open(PAGE.as_uri())
