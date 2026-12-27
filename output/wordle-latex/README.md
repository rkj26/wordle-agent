# Training an RL Agent to Work on Wordle

The article uses the standard LaTeX article class and default Latin Modern serif font, numbered section headings, justified paragraphs and a single column with one-inch margins. Paragraphs have no first-line indent and are separated by a fixed 6 pt gap. Page bottoms can vary to avoid stretching the vertical spacing.

Run these commands from this directory with TeX Live installed.

```sh
xelatex main.tex
xelatex main.tex
```

Edit `article.tex` for content, native equations and booktabs tables. The preamble is in `main.tex`. Every figure is editable LaTeX source in `figures/*.tex`. The result charts use pgfplots with their data inline. The diagrams and tile boards use TikZ. The PDF embeds them all as vector graphics. PNG exports are included for the Markdown version.

For a blog editor supporting MathJax or KaTeX, use `blog.md` and upload the adjacent figures. Adjust the image paths for your hosting. Markdown and LaTeX are separate copies.

Architecture drawing conventions were informed by [David Stutz’s TikZ examples](https://davidstutz.de/illustrating-convolutional-neural-networks-in-latex-with-tikz/). The diagrams here were drawn for this project's implemented networks.

The document reports completed experiments and two checkpoints from the unfinished 10,000-iteration runs. The separate controlled reruns are excluded. Repository paths under Code and data refer to the Wordle Agent project.

The prose follows ASD-STE100 principles for short sentences, direct verbs and consistent terminology. Technical names remain where needed. This is an editorial application of the [ASD-STE100 writing guidance](https://www.asd-ste100.org/assets/files/ASD-STE100_ISSUE9.pdf), without a formal dictionary-compliance certification.
