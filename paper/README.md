# Research Paper Package

## Files

- `main.tex`: complete two-column manuscript.
- `main.pdf`: compiled eight-page paper.
- `references.bib`: BibTeX literature database.
- `generate_figures.py`: reproducibly generates the paper figures.
- `figures/`: architecture, preprocessing, results, and application figures.
- `assets/preprocessing/`: intermediate images used by the preprocessing figure.

## Rebuild

From the repository root:

```powershell
.\.venv\Scripts\python.exe paper\generate_figures.py
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Before Submission

1. Replace the author, affiliation, city, and email placeholders.
2. Confirm author contributions, funding, and conflicts of interest.
3. Select a target journal or conference and apply its official LaTeX template.
4. Verify the Kaggle dataset licence and permission to reproduce example images.
5. Have every author check the technical claims and bibliography.
6. Do not present the quality, stability, or feedback scores as clinically validated.
7. Prefer a participant-independent validation study before claiming generalization.
