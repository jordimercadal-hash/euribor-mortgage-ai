"""Build manuscript.md, manuscript.pdf and manuscript.docx from manuscript_template.md.

    python manuscript/build_manuscript.py

Every number quoted in the text is a {{placeholder}} in manuscript_template.md, filled here
from results/key_numbers.json and results/tables, so the prose cannot drift from the code.

Exhibits are inserted where manuscript.md contains markers such as
    <!-- table: table3_decisions -->      or      <!-- figure: fig2_breakeven -->
Table contents are read from results/tables/*.csv, so the documents always match the latest
run of run_all.py. The script also prints the body word count (abstract, exhibits, references
and annexes excluded), which the guidelines limit to 2,000-3,000 words.
"""
from __future__ import annotations

import re
from pathlib import Path

import markdown
import pandas as pd
import pymupdf
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"
OUT_PDF, OUT_DOCX = HERE / "manuscript.pdf", HERE / "manuscript.docx"
TEMPLATE, OUT_MD = HERE / "manuscript_template.md", HERE / "manuscript.md"

STRAT_NAMES = {"No change": "No-change rule", "Market": "Market forwards", "Ridge": "Ridge regression",
               "RandomForest": "Random forest", "GradientBoosting": "Gradient boosting (main)",
               "Always fixed": "Always fixed", "Always variable": "Always variable",
               "Oracle": "Oracle (hindsight)"}


def eur(v):
    return f"{v:,.0f}"


def f1(v):
    return f"{v:.1f}"


def f2(v):
    return f"{v:.2f}"


def f3(v):
    return f"{v:.3f}"


# ------------------------------------------------------------------------------- exhibits
def t_data():
    d = pd.read_csv(TAB / "table1_data.csv")
    d["Period"] = d["Start"] + " to " + d["End"]
    return d[["Series", "Source", "Code", "Period"]]


def t_forecasts():
    d = pd.read_csv(TAB / "table2_forecasts.csv", index_col=0)
    out = pd.DataFrame({"Forecast": [STRAT_NAMES.get(i, i) for i in d.index]})
    out["RMSE (pp)"] = d["RMSE (pp)"].map(f2).values
    out["Bias (pp)"] = d["Bias (pp)"].map(f2).values
    out["OOS R² vs no-change"] = d["OOS R2 vs no-change (%)"].map(lambda v: f"{v:.0f}%").values
    out["DM p vs no-change"] = d["DM p-value vs no-change"].map(lambda v: "" if pd.isna(v) else f2(v)).values
    out["DM p vs market"] = d["DM p-value vs market"].map(lambda v: "" if pd.isna(v) else f2(v)).values
    return out


def t_decisions():
    d = pd.read_csv(TAB / "table3_decisions.csv", index_col=0)
    out = pd.DataFrame({"Strategy": [STRAT_NAMES.get(i, i) for i in d.index]})
    out["Variable chosen"] = d["Variable chosen (%)"].map(lambda v: f"{v:.0f}%").values
    out["Hit rate"] = d["Hit rate (%)"].map(lambda v: f"{v:.0f}%").values
    out["Saving vs fixed (€)"] = d["Saving vs always fixed (EUR)"].map(eur).values
    out["Mean regret (€)"] = d["Mean regret (EUR)"].map(eur).values
    out["95th pct regret (€)"] = d["95th pct regret (EUR)"].map(eur).values
    out["Mean payment shock"] = d["Mean payment shock (%)"].map(lambda v: f"{v:.1f}%").values
    out["Worst monthly rise (€)"] = d["Worst monthly increase (EUR)"].map(eur).values
    out["Switches / year"] = d["Switches per year"].map(f1).values
    return out


def t_periods():
    d = pd.read_csv(TAB / "table4_periods.csv", index_col=0)
    cols = ["Always variable", "No change", "Market", "Ridge", "RandomForest", "GradientBoosting", "Oracle"]
    out = pd.DataFrame({"Decision period": d.index, "n": d["Decisions"].astype(int).values})
    for c in cols:
        out[STRAT_NAMES[c].replace(" (main)", "")] = d[c].map(eur).values
    return out


def t_robustness():
    d = pd.read_csv(TAB / "table5_robustness.csv", index_col=0)
    cols = ["Always variable", "No change", "Market", "Ridge", "RandomForest", "GradientBoosting", "Oracle"]
    out = pd.DataFrame({"Specification": d.index, "n": d["Decisions"].astype(int).values})
    for c in cols:
        out[STRAT_NAMES[c].replace(" (main)", "")] = d[c].astype(float).map(eur).values
    return out


def t_bootstrap():
    d = pd.read_csv(TAB / "table6_bootstrap.csv", index_col=0)
    d = d[d.index.str.startswith("GradientBoosting") | d.index.str.endswith("- No change")]
    out = pd.DataFrame({"Comparison (model minus benchmark)": [
        " minus ".join(STRAT_NAMES[p].replace(" (main)", "") for p in i.split(" - ")) for i in d.index]})
    out["Extra interest (€)"] = d["Mean extra interest (EUR)"].map(eur).values
    out["95% CI"] = [f"[{eur(a)}, {eur(b)}]" for a, b in zip(d["95% CI low"], d["95% CI high"])]
    out["P(model not cheaper)"] = d["Share of draws model not cheaper"].map(f2).values
    return out


def t_margin():
    d = pd.read_csv(TAB / "table7_margin.csv")
    d = d[d["strategy"].isin(["No change", "Market", "GradientBoosting"])]
    out = pd.DataFrame({"Margin (pp)": d["margin"].map(f2).values,
                        "Strategy": d["strategy"].map(lambda s: STRAT_NAMES[s].replace(" (main)", "")).values})
    out["Variable chosen"] = d["Variable chosen (%)"].map(lambda v: f"{v:.0f}%").values
    out["Saving vs fixed (€)"] = d["Saving vs always fixed (EUR)"].map(eur).values
    out["Worst payment shock"] = d["Worst payment shock (%)"].map(lambda v: f"{v:.0f}%").values
    return out


def t_shap():
    d = pd.read_csv(TAB / "table8_shap.csv", index_col=0)
    return pd.DataFrame({"Feature": d.index, "Mean |SHAP| (pp)": d["Mean |SHAP|"].map(f3).values,
                         "Higher value pushes forecast": d["Direction"].map(
                             {"+": "up", "-": "down"}).values})


def t_hparams():
    d = pd.read_csv(TAB / "tableA1_hyperparameters.csv")
    rows = []
    for m, g in d.groupby("model", sort=False):
        cols = [c for c in g.columns if c not in ("year", "model", "n_train", "n_train_eur") and g[c].notna().any()]
        combos = g[cols].astype(str).agg(", ".join, axis=1).value_counts()
        rows.append({"Model": m, "Tuned parameters": ", ".join(cols),
                     "Most chosen setting (years)": f"{combos.index[0]} ({combos.iloc[0]} of {len(g)})",
                     "Training rows (first→last year)": f"{g['n_train'].iloc[0]}→{g['n_train'].iloc[-1]}"})
    return pd.DataFrame(rows)


TABLES = {
    "table1_data": (t_data, "Table 1. Data sources (all free, no registration)",
                    "Market rates are monthly averages. Inflation and unemployment enter with 1- and 2-month "
                    "publication lags. The yield curve is used only for the market benchmark."),
    "table2_forecasts": (t_forecasts, "Table 2. Forecast accuracy, average Euribor change at resets (5-year horizon)",
                         "Out-of-sample decisions Jan 2005 – Jan 2023 (n = 217, overlapping). OOS R² = 1 − SSE(model)/SSE(no change). "
                         "Bias = mean forecast − mean outcome. DM = Diebold-Mariano test, squared loss, Newey-West variance (46 lags), "
                         "Harvey-Leybourne-Newbold correction."),
    "table3_decisions": (t_decisions, "Table 3. The money result: €200,000, 25-year loan, interest paid in the first 5 years",
                         "Averages over 217 monthly decisions. Hit rate = share of decisions matching the cheaper option in hindsight. "
                         "Regret = interest paid minus the hindsight-optimal choice. Payment shock = largest monthly payment within "
                         "5 years relative to the first payment (zero for fixed)."),
    "table4_periods": (t_periods, "Table 4. Average saving vs always fixed (€), by decision period",
                       "Positive = cheaper than taking the fixed loan. Same 217 decisions as Table 3."),
    "table5_robustness": (t_robustness, "Table 5. Robustness: average saving vs always fixed (€) under alternative designs",
                          "Each row is a complete walk-forward re-run. Rows marked [Exploratory] drop the two level features "
                          "(r1, real_r1); that variant was designed after seeing the main results and is reported as a diagnostic."),
    "table6_bootstrap": (t_bootstrap, "Table 6. Is the difference real? Circular block bootstrap of extra interest paid",
                         "Positive = the model paid more interest than the benchmark. Block length 46 months (the label overlap), "
                         "2,000 draws."),
    "table7_margin": (t_margin, "Table 7. Cautious households: go variable only if it looks cheaper by at least the margin",
                      "Margin in percentage points of the average rate. Main specification."),
    "table8_shap": (t_shap, "Table 8. Drivers of the gradient-boosting forecast (SHAP, euro-area months)",
                    "Model refitted on all labelled data (for interpretation only). Direction = sign of the correlation "
                    "between the feature and its SHAP value."),
    "tableA1_hyperparameters": (t_hparams, "Table A1. Hyper-parameters chosen by purged cross-validation",
                                "Re-tuned every January on past data only; grids in src/euribor_ai/models.py."),
}

FIGURES = {
    "fig1_rates": ("Figure 1. Spanish new mortgage rates and 12-month Euribor",
                   "Source: ECB MFI interest rate statistics and ECB money-market data."),
    "fig2_breakeven": ("Figure 2. The decision: forecast vs breakeven rise of Euribor",
                       "Variable is chosen when a forecast lies below the black breakeven line. Shaded bands mark "
                       "the 2008-13 and 2020-22 periods."),
    "fig3_risk_return": ("Figure 3. Savings against payment risk for each strategy", ""),
    "fig4_periods": ("Figure 4. Savings by decision period", ""),
    "fig5_margin": ("Figure 5. Safety margin: savings vs worst payment shock", ""),
    "fig6_shap": ("Figure 6. Feature importance of the gradient-boosting model (mean |SHAP|)", ""),
}

MARKER = re.compile(r"<!--\s*(table|figure):\s*([\w]+)\s*-->")


# ------------------------------------------------------------------------------- word count
def body_word_count(md: str) -> int:
    body = md.split("## 1.", 1)[1] if "## 1." in md else md
    body = re.split(r"\n## (References|Annex|Acknowledg)", body)[0]
    body = MARKER.sub("", body)
    body = re.sub(r"[#*`|>_\-]", " ", body)
    return len(re.findall(r"[A-Za-z0-9€%][\w'’.,%€-]*", body))


# ------------------------------------------------------------------------------- PDF
CSS = """
* {font-family: sans-serif;}
body {font-size: 10pt; line-height: 1.38; color: #191919;}
h1 {font-size: 17pt; color: #1b2a4a; margin-bottom: 2pt;}
h2 {font-size: 12.5pt; color: #1b2a4a; margin-top: 12pt; margin-bottom: 3pt;}
h3 {font-size: 10.5pt; color: #1b2a4a; margin-top: 8pt; margin-bottom: 2pt;}
p {margin-top: 0; margin-bottom: 5pt; text-align: justify;}
li {margin-bottom: 2pt;}
table {border-collapse: collapse; width: 100%; font-size: 7.6pt; margin-top: 2pt;}
th {background-color: #e8edf5; font-weight: bold; padding: 2pt 3pt; border-bottom: 1px solid #8a8a8a; text-align: left;}
td {padding: 1.6pt 3pt; border-bottom: 0.5px solid #d8d8d8;}
.cap {font-weight: bold; font-size: 8.6pt; color: #1b2a4a; margin-top: 8pt; margin-bottom: 2pt;}
.note {font-size: 7.4pt; color: #555555; margin-top: 2pt; margin-bottom: 8pt; text-align: left;}
.abstract {font-size: 9.2pt; background-color: #f3f5f9; padding: 6pt;}
img {width: 100%;}
"""


def html_exhibit(kind, name):
    if kind == "table":
        fn, title, note = TABLES[name]
        df = fn()
        head = "".join(f"<th>{c}</th>" for c in df.columns)
        rows = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in df.astype(str).values)
        return (f'<p class="cap">{title}</p><table><tr>{head}</tr>{rows}</table>'
                f'<p class="note">{note}</p>')
    title, note = FIGURES[name]
    return f'<p class="cap">{title}</p><img src="{name}.png"/><p class="note">{note}</p>'


def build_pdf(md: str):
    def repl(m):
        return "\n\n" + html_exhibit(m.group(1), m.group(2)) + "\n\n"
    md2 = MARKER.sub(repl, md)
    md2 = md2.replace("<!-- abstract -->", '<div class="abstract">').replace("<!-- /abstract -->", "</div>")
    body = markdown.markdown(md2, extensions=["sane_lists", "tables"])
    story = pymupdf.Story(html=body, user_css=CSS, archive=pymupdf.Archive(str(FIG)))
    writer = pymupdf.DocumentWriter(str(OUT_PDF))
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (58, 54, -58, -54)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    doc = pymupdf.open(str(OUT_PDF))
    for i, page in enumerate(doc):
        page.insert_text((mediabox.width / 2 - 8, mediabox.height - 28), f"{i + 1}", fontsize=8,
                         color=(0.4, 0.4, 0.4))
    n = len(doc)
    tmp = OUT_PDF.with_suffix(".tmp.pdf")
    doc.save(str(tmp), garbage=4, deflate=True, deflate_images=True)  # de-duplicate and compress
    doc.close()
    tmp.replace(OUT_PDF)
    return n


# ------------------------------------------------------------------------------- DOCX
def add_runs(p, text, size=None, color=None):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*"):
            r = p.add_run(part[1:-1]); r.italic = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = "Courier New"
        else:
            r = p.add_run(re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", part))
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color)


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def docx_exhibit(doc, kind, name):
    if kind == "table":
        fn, title, note = TABLES[name]
        df = fn().astype(str)
        add_runs(doc.add_paragraph(), f"**{title}**", 9, "1B2A4A")
        t = doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Table Grid"
        for j, c in enumerate(df.columns):
            cell = t.rows[0].cells[j]
            cell.text = ""
            add_runs(cell.paragraphs[0], f"**{c}**", 7.5)
            shade(cell, "E8EDF5")
        for r in df.values:
            cells = t.add_row().cells
            for j, v in enumerate(r):
                cells[j].text = ""
                add_runs(cells[j].paragraphs[0], v, 7.5)
        add_runs(doc.add_paragraph(), note, 7.5, "555555")
    else:
        title, note = FIGURES[name]
        add_runs(doc.add_paragraph(), f"**{title}**", 9, "1B2A4A")
        doc.add_picture(str(FIG / f"{name}.png"), width=Cm(15.5))
        if note:
            add_runs(doc.add_paragraph(), note, 7.5, "555555")


def build_docx(md: str):
    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2)
        s.top_margin = s.bottom_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name = "Calibri"; st.font.size = Pt(10.5)
    lines = md.replace("<!-- abstract -->", "").replace("<!-- /abstract -->", "").split("\n")
    para = []

    def flush():
        if para:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, " ".join(para))
            para.clear()

    for line in lines:
        m = MARKER.search(line)
        if m:
            flush(); docx_exhibit(doc, m.group(1), m.group(2)); continue
        if line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            h = doc.add_heading(level=min(level, 3))
            add_runs(h, line.lstrip("#").strip())
        elif re.match(r"^\s*([-*]|\d+\.)\s+", line):
            flush()
            style = "List Number" if re.match(r"^\s*\d+\.", line) else "List Bullet"
            add_runs(doc.add_paragraph(style=style), re.sub(r"^\s*([-*]|\d+\.)\s+", "", line))
        elif not line.strip():
            flush()
        else:
            para.append(line.strip())
    flush()
    doc.save(str(OUT_DOCX))


# ------------------------------------------------------------------------------- numbers
def numbers() -> dict:
    import json
    k = json.loads((ROOT / "results" / "key_numbers.json").read_text())
    dec = pd.read_csv(TAB / "table3_decisions.csv", index_col=0)
    fm = pd.read_csv(TAB / "table2_forecasts.csv", index_col=0)
    per = pd.read_csv(TAB / "table4_periods.csv", index_col=0)
    rob = pd.read_csv(TAB / "table5_robustness.csv", index_col=0)
    boot = pd.read_csv(TAB / "table6_bootstrap.csv", index_col=0)
    mg = pd.read_csv(TAB / "table7_margin.csv").set_index(["margin", "strategy"])
    n = {}
    for s in dec.index:
        n[f"saving_{s}"] = eur(dec.loc[s, "Saving vs always fixed (EUR)"])
        n[f"hit_{s}"] = f"{dec.loc[s, 'Hit rate (%)']:.0f}"
        n[f"shock_{s}"] = f1(dec.loc[s, "Mean payment shock (%)"])
    for s in fm.index:
        n[f"r2_{s}"] = f"{fm.loc[s, 'OOS R2 vs no-change (%)']:.0f}"
        n[f"bias_{s}"] = f2(fm.loc[s, "Bias (pp)"])
    n["dm_gb"] = f2(fm.loc["GradientBoosting", "DM p-value vs no-change"])
    n["no_change_share"] = f"{k['no_change_share_of_oracle_pct']:.0f}"
    n["share_oracle"] = f"{k['share_oracle_variable_pct']:.0f}"
    n["worst_var_eur"] = eur(dec.loc["Always variable", "Worst monthly increase (EUR)"])
    sv = dec["Saving vs always fixed (EUR)"]
    n["gap_ridge"] = eur(sv["No change"] - sv["Ridge"])
    n["gap_market"] = eur(sv["No change"] - sv["Market"])
    b = boot.loc["GradientBoosting - No change"]
    n["boot_gb_nc"], n["boot_gb_nc_lo"], n["boot_gb_nc_hi"] = (
        eur(b["Mean extra interest (EUR)"]), eur(b["95% CI low"]), eur(b["95% CI high"]))
    p = per.loc["2020-22 pandemic & inflation shock"]
    for key, col in [("var", "Always variable"), ("nc", "No change"), ("gb", "GradientBoosting"),
                     ("rf", "RandomForest"), ("ridge", "Ridge")]:
        n[f"p2022_{key}"] = eur(-p[col])
    c = rob.loc["Constant 1pp spread"]
    n["const_gb_gap"] = eur(c["GradientBoosting"] - c["No change"])
    n["sf_ridge"] = eur(rob.loc["[Exploratory] Main (5-year horizon)", "Ridge"])
    n["m05_nc_saving"] = eur(mg.loc[(0.5, "No change"), "Saving vs always fixed (EUR)"])
    n["m05_nc_shock"] = f1(mg.loc[(0.5, "No change"), "Mean payment shock (%)"])
    n["m10_nc_saving"] = eur(mg.loc[(1.0, "No change"), "Saving vs always fixed (EUR)"])
    n["m10_nc_worst"] = f"{mg.loc[(1.0, 'No change'), 'Worst payment shock (%)']:.0f}"
    cs = k["case2022"]
    n.update({"case_e": f2(cs["euribor"]), "case_f": f2(cs["fixed_rate"]), "case_v": f2(cs["variable_rate"]),
              "case_extra": eur(cs["extra_interest_variable"]), "case_pay_fixed": eur(cs["pay_fixed"]),
              "case_pay_start": eur(cs["pay_variable_start"]), "case_pay_max": eur(cs["pay_variable_max"])})
    for key, s in [("nc", "No change"), ("gb", "GradientBoosting"), ("mkt", "Market"), ("rf", "RandomForest")]:
        n[f"case_{key}"] = "variable" if cs["choices"][s] else "fixed"
    return n


def fill(template: str) -> str:
    n = numbers()
    missing = sorted(set(re.findall(r"\{\{([^}]+)\}\}", template)) - set(n))
    if missing:
        raise KeyError(f"no value for placeholders: {missing}")
    return re.sub(r"\{\{([^}]+)\}\}", lambda m: n[m.group(1)], template)


def main():
    md = fill(TEMPLATE.read_text())
    OUT_MD.write_text(md)
    n_pages = build_pdf(md)
    build_docx(md)
    print(f"manuscript.pdf ({n_pages} pages) and manuscript.docx written; "
          f"body word count = {body_word_count(md)}")


if __name__ == "__main__":
    main()
