"""Execute imports and Section 2.1 locally, saving notebook outputs.

Skips IBM account setup, backend queries, and the unrelated appendix.
Run: MPLCONFIGDIR=/tmp/superresolution-mpl .venv/bin/python scripts/run_heisenberg_analytical_section.py
"""

import base64
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    path = ROOT / "report_Heisenberg.ipynb"
    notebook = json.loads(path.read_text())
    namespace = {"__name__": "__main__"}
    output = []

    def display(value):
        data = {"text/plain": repr(value)}
        for method, mime in [("_repr_html_", "text/html"), ("_repr_latex_", "text/latex")]:
            formatter = getattr(value, method, None)
            if formatter:
                rendered = formatter()
                if rendered is not None:
                    data[mime] = rendered
        output.append({"output_type": "display_data", "data": data, "metadata": {}})

    def show(*args, **kwargs):
        for number in plt.get_fignums():
            figure = plt.figure(number)
            buffer = BytesIO()
            figure.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
            output.append({"output_type": "display_data", "data": {
                "image/png": base64.b64encode(buffer.getvalue()).decode(),
                "text/plain": repr(figure)}, "metadata": {}})
            plt.close(figure)

    count = 0
    in_section = False
    for index, cell in enumerate(notebook["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            if "## 2.1 Analytical distribution" in source:
                in_section = True
            if source.strip() == "# Appendix":
                break
            continue
        if index != 0 and not in_section:
            continue
        print(f"Executing notebook cell {index}", flush=True)
        output = []
        stdout, stderr = StringIO(), StringIO()
        namespace["display"] = display
        plt.show = show
        with redirect_stdout(stdout), redirect_stderr(stderr):
            exec(compile(source, f"{path.name}:cell_{index}", "exec"), namespace)
        for name, buffer in [("stdout", stdout), ("stderr", stderr)]:
            if buffer.getvalue():
                output.append({"output_type": "stream", "name": name,
                               "text": buffer.getvalue().splitlines(keepends=True)})
        count += 1
        cell["execution_count"] = count
        cell["outputs"] = output
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    print(namespace["summary"].to_string(index=False))
    print(namespace["sensitivity"].to_string(index=False))
    print(f"Saved {count} executed cells to {path.name}")


if __name__ == "__main__":
    main()
