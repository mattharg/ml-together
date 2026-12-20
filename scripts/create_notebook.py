# scripts/create_notebook.py
import json
from pathlib import Path

cells = [
    ("markdown", "# First look: predicting iris species\n\nThe classic \"hello world\" of machine learning..."),
    ("code", "import matplotlib.pyplot as plt\nimport numpy as np\n..."),
    # ... all 12 cells
]

nb = {
    "cells": [
        {
            "cell_type": cell_type,
            "metadata": {},
            "source": source.split("\n"),
            "outputs": [],
        }
        for cell_type, source in cells
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.12.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

Path("notebooks/01-first-look.ipynb").write_text(json.dumps(nb, indent=1))

