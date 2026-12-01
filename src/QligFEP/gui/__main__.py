"""Module entrypoint for ``python -m QligFEP.gui``."""

import sys

from QligFEP.gui.app import main_exe

if __name__ == "__main__":
    sys.exit(main_exe())
