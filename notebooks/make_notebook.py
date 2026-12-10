"""Generate notebooks/reproduce.ipynb (run once; the notebook itself is committed)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = [
    nbf.v4.new_markdown_cell(
        "# Fixed or variable? Reproduce the whole study\n\n"
        "This notebook runs the complete pipeline (download → features → purged walk-forward "
        "models → euro results → tables and figures) and shows the main exhibits. "
        "It works locally or on Google Colab. Runtime about 15 minutes."),
    nbf.v4.new_code_cell(
        "import os, sys, subprocess\n"
        "IN_COLAB = 'google.colab' in sys.modules\n"
        "if IN_COLAB:\n"
        "    # upload/clone the repository first, then:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'])\n"
        "ROOT = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()\n"
        "os.chdir(ROOT); sys.path.insert(0, os.path.join(ROOT, 'src'))\n"
        "print(ROOT)"),
    nbf.v4.new_markdown_cell("## 1. Run the pipeline\nUses cached raw data in `data/raw` (re-download with `--refresh`)."),
    nbf.v4.new_code_cell("!{sys.executable} run_all.py"),
    nbf.v4.new_markdown_cell("## 2. Unit tests (look-ahead, purging, mortgage maths)"),
    nbf.v4.new_code_cell("!{sys.executable} -m pytest -q"),
    nbf.v4.new_markdown_cell("## 3. Main results"),
    nbf.v4.new_code_cell(
        "import pandas as pd\nfrom IPython.display import Image, display, Markdown\n"
        "for t in ['table2_forecasts','table3_decisions','table4_periods','table5_robustness','table6_bootstrap']:\n"
        "    display(Markdown(f'### {t}')); display(pd.read_csv(f'results/tables/{t}.csv', index_col=0).round(2))"),
    nbf.v4.new_code_cell(
        "for f in sorted(os.listdir('results/figures')):\n"
        "    display(Markdown(f'### {f}')); display(Image(filename=f'results/figures/{f}'))"),
]
nb["cells"] = cells
nbf.write(nb, "notebooks/reproduce.ipynb")
print("written notebooks/reproduce.ipynb")
