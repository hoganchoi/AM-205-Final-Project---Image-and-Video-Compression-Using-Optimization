# AM 205 final paper (LaTeX project)

Chenyu (Austin) Zhang and Hogan Choi. Due **Tue Dec 8, 2026, 5 pm** on Gradescope.
Draft of Dec 6, 2026, laid out like the course's example paper (`am205-paper-template.pdf`).

## Compile

- Overleaf: New Project, Upload Project, choose this zip. The default compiler (pdfLaTeX + BibTeX) works.
- Locally: `latexmk -pdf main.tex` (or pdflatex, bibtex, pdflatex, pdflatex).

## Files

| File | What it is | Status |
|---|---|---|
| `main.tex` | Preamble, title, order of sections | done |
| `sections/0_page_zero.tex` | Textbook chapter, contributions, use of AI tools, other sources | draft with TODOs |
| `sections/1_introduction.tex` | Introduction | done except one sentence with the findings |
| `sections/2_problem_setup.tex` | Low-rank approximation, one term at a time, video | done |
| `sections/3_algorithms.tex` | Algorithm 1; ALS and the proof that it finds the SVD; gradient descent analysis; implementation and cost | done, check it |
| `sections/4_experiments.tex` | Design of E1-E3 with placeholders for numbers and figures | design only |
| `sections/5_discussion.tex`, `6_conclusion.tex` | Blank (TODO), as agreed | after the results |
| `sections/A_code.tex` | Code availability (appendix, does not count toward the 10 pages) | TODO |
| `references.bib` | 12 cited references (alpha style), checked; plus 4 uncited spares (two are possible data sources) | done |
| `EXPERIMENT_PLAN.md` | Everything Hogan needs to implement and run E1-E3 | for Hogan |
| `figures/` | Put the figure PDFs here under the names in `figures/README.txt` | empty |

## Placeholders

Everything unfinished is orange in the PDF:
- `\todo{...}` text still to write; `\result{...}` a number the experiments will supply;
- orange boxes: figures. `\figorbox{name}{height}{text}` shows `figures/name.pdf` as soon as that file exists,
  so dropping Hogan's PDFs into `figures/` is enough. Each box is about as tall as the figure should be.

Before submitting, search the project for `\todo` and `\result`: none may remain.

## Length

The handout allows 10 pages including figures and references; page zero comes before page 1, and a code appendix may go beyond the 10 pages.
With the placeholders, Sections 1-6 plus the references now take about 8.6 pages. Discussion and
Conclusion add about half a page, so to finish near 9 pages keep each results paragraph to about five lines
and fold the "We expect ..." sentences of Section 4 into the results ("as predicted by (11), ...").
If it runs long, shorten first: the Setup paragraph of Section 4, then the "Imbalance" paragraph.

## Notes on Section 3

- The proof (Steps 1-5) is Austin's derivation from the interview drafts, shortened. Notation changes:
  iterates now carry superscripts, `u^(t)`, `v^(t)`, so that `v_1, v_2, ...` can mean singular vectors without
  a clash; `r_j = sigma_{j+1}/sigma_j` and `gamma_j = r_j^2` is the ALS factor per sweep.
- The gradient-descent analysis is new (Claude, Dec 6): stationary points (only the top pair are minima;
  all others are strict saddles, eq. (9)), the balance identity, the Hessian eigenvalues at the minimizer
  (eq. (10)), the stability limit `alpha < 1/sigma_1` and the factor `1 - eta(1 - sigma_2/sigma_1)` (eq. (11)).
  Claude checked (10) and the other formulas numerically on a small random matrix. Re-derive them
  yourselves: you need to be able to explain every step, and the AI statement on page zero says who did what.
- The old title was "Low-Rank Image and Video Compression by Optimization: Recovering the SVD and Going
  Beyond It". The weighted loss is no longer in the paper, so the draft uses "Low-Rank Image and Video
  Compression by Alternating Least Squares and Gradient Descent". Change it in `main.tex` if you prefer.

## Page zero

The AI statement is drafted from what Claude actually did (theory text, gradient-descent analysis,
experimental design, writing). The handout says AI use "must be explicitly and fully described" and that
this is enforced strictly, and asks for extra pages if the use is significant. Complete it before submitting.
