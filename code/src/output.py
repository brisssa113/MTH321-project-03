from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':10,
                     'axes.titlesize':10,'axes.labelsize':10,'legend.fontsize':8,
                     'savefig.dpi':180})
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results"

def setup():
    for folder in ("data","generated","figures"):
        (OUT/folder).mkdir(parents=True, exist_ok=True)

def table(key, headers, rows):
    lines = [r"\begin{tabular}{"+"l"*len(headers)+"}",r"\toprule",
             " & ".join(headers)+r"\\",r"\midrule"]
    lines.extend(" & ".join(map(str,row))+r"\\" for row in rows)
    lines.extend([r"\bottomrule",r"\end{tabular}"])
    (OUT/"generated"/(key+".tex")).write_text("\n".join(lines)+"\n", encoding="utf8")

def csvfile(key, header, rows):
    with (OUT/"data"/(key+".csv")).open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def save(fig,key):
    from figure_labels import apply
    apply(fig,key)
    if not fig.get_constrained_layout():
        fig.tight_layout()
    fig.savefig(OUT/"figures"/(key+".pdf"),bbox_inches="tight")
    fig.savefig(OUT/"figures"/(key+".png"),dpi=175,bbox_inches="tight")
    plt.close(fig)
