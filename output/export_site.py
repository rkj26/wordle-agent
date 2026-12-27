"""Export the article to rakshit-site's existing LaTeX post renderer."""
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT.parent / "rakshit-site"
SOURCE = ROOT / "output" / "wordle-latex"
ASSETS = SITE / "public" / "projects" / "wordle" / "article"

# Screen-reader text for each figure. Captions stay in article.tex.
ALT = {
    "alley": "Tiles for the guess ALLEY against APPLE. A is correct, the first L and E are misplaced, the second L is an extra copy and Y is absent.",
    "positions": "Grid of five positions by 26 letters. A is green in position 1, L is yellow in 2 and grey in 3, E is yellow in 4 and Y is grey in 5.",
    "actor-critic": "Two separate networks read 417 inputs through two 256-unit tanh layers. The actor outputs 20 word probabilities and the critic outputs one value.",
    "gru": "A GRU unrolled over five letters. The board sets its first hidden state, and the start token then T, I, G and E are the inputs that score TIGER.",
    "green-bias": "Four line charts over 1,000 iterations. Policy 9B with the green bias solves 293 games, 9B without it at evaluation solves 233 and 9A solves 197.",
    "dictionary": "Four line charts over 1,000 iterations. Training with the dictionary reaches about 70 percent held-out wins, against 27 percent for dictionary use at evaluation only.",
    "stone": "Two games with the answer STONE. The word-level agent plays CRANE, ISSUE, HOUSE, ISSUE, ISSUE and loses. The dictionary agent plays STALE, STINE, STONE and wins.",
    "reward": "Two line charts of held-out win rate. Without the green bias the terminal reward stays near zero. With it, all three rewards reach 70 to 73 percent.",
}


def export():
    body = (SOURCE / "article.tex").read_text()
    body = body.replace("\\maketitle", "")
    # Browser layout does not use TeX's print-only boxes or column dimensions.
    body = body.replace("\\noindent\\begin{minipage}{\\linewidth}", "\\begin{figure}")
    body = body.replace("\\end{minipage}", "\\end{figure}")
    body = body.replace("\\captionof{figure}", "\\caption")
    body = re.sub(r"\\label\{[^}]+\}", "", body)
    body = body.replace("\\small\\renewcommand{\\arraystretch}{1.26}\n", "")
    body = body.replace("\\setlength{\\tabcolsep}{5pt}\n", "")

    def table(match):
        columns = match.group(1).count("\\raggedright")
        return "\\begin{tabular}{" + "l" * columns + "}\n"

    body = re.sub(r"\\begin\{tabular\}\{(.*?)\n\\toprule\n", table, body, flags=re.S)
    body = body.replace("\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lccccc@{}}",
                        "\\begin{tabular}{lccccc}")
    body = body.replace("\\end{tabular*}", "\\end{tabular}")
    body = body.replace("\\toprule\n", "")
    body = body.replace("\\midrule\n", "").replace("\\bottomrule\n", "")
    body = re.sub(r"\\nolinkurl\{([^}]+)\}",
                  lambda m: "\\texttt{" + m.group(1).replace("_", "\\_") + "}", body)
    # TikZ sources remain in the download. The site uses their existing renders.
    body = re.sub(r"\\resizebox\{\\linewidth\}\{!\}\{\\input\{figures/([^}]+)\.tex\}\}",
                  lambda m: "\\includegraphics[width=\\linewidth,alt={" + ALT[m.group(1)] + "}]{figures/" + m.group(1) + ".png}", body)
    body = body.replace("{figures/", "{/projects/wordle/article/")
    preamble = r"""\documentclass{article}
\usepackage{amsmath,amssymb,graphicx,hyperref}
\title{Training an RL Agent to Work on Wordle}
\author{Rakshit}
\date{2026-12-27}
\begin{document}
"""
    links = r"""
\href{/projects/wordle}{Watch the trained agent play Wordle.}
\href{/projects/wordle/article/Wordle-PPO.pdf}{Download the PDF.}
\href{/projects/wordle/article/wordle-latex.zip}{Download the LaTeX source.}

"""
    # Put the project links after the introduction, preserving the post preview.
    position = body.index("\\section")
    body = body[:position] + links + body[position:]
    target = SITE / "posts" / "training-an-rl-agent-to-work-on-wordle.tex"
    target.write_text(preamble + body + "\n\\end{document}\n")
    ASSETS.mkdir(parents=True, exist_ok=True)
    for image in (SOURCE / "figures").glob("*.png"):
        shutil.copy2(image, ASSETS / image.name)
    shutil.copy2(ROOT / "output/pdf/Wordle-PPO.pdf", ASSETS / "Wordle-PPO.pdf")
    shutil.copy2(ROOT / "output/wordle-latex.zip", ASSETS / "wordle-latex.zip")
    print(target)


if __name__ == "__main__":
    export()
