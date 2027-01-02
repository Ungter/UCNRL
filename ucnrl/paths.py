"""Where the project lies: everything it reads and writes by default is found from here, whatever folder it was cloned into and wherever it is started from."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
