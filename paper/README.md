# DASF-Net and RAC-Soft-NMS

[Read the paper](DASF-Net.pdf) · [Project overview](../README.md) · [Code](../code/README.md)

The submitted PDF contains eight pages of main text and five pages of supplementary material. The manuscript uses the CVPR author kit for typesetting.

## Build

From the repository root, run these commands with TeX Live and BibTeX installed.

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

This builds `main.pdf` and leaves the submitted `DASF-Net.pdf` intact. To build without latexmk, run `pdflatex main.tex`, `bibtex main`, then `pdflatex main.tex` twice.

## Source files

- [main.tex](main.tex) includes the main text and [appendix.tex](appendix.tex).
- [references.bib](references.bib), [cvpr.sty](cvpr.sty) and [ieeenat_fullname.bst](ieeenat_fullname.bst) provide references and formatting.
- [figures/](figures/) contains the PDF figures and two PNG previews for the project homepage.
- [tables/](tables/) contains the main comparison, supplementary tables and Algorithm S1.
- [data/](data/) contains the CSV files accompanying the paper. For the chest radiographs, follow the [dataset instructions](../code/README.md).
