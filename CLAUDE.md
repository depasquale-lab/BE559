# BE559 book: guide for Claude

Read this first, then `README.md`, which has the build commands and book conventions. BE 559 is co-taught by Brian DePasquale and Mike Economo, and either of them may be the person you are working with. Keep this file current: when you finish a piece of work, update "Current state" and "Open decisions".

## Rules that matter most

1. **This repository and the website are public.** Never add solutions, answer keys, exams, quizzes, question banks, grades, rosters, or student names, in any file, on any branch, or in a commit message. Deleting them later does not remove them from git history.
2. **Do not merge to `main` without an explicit go-ahead from Brian or Mike.** Pushing to `main` publishes the site.
3. **Work on a branch and open a pull request.** `pr-check` builds it and posts a preview link on the PR.
4. **Ask before changing dates or policies in `appendix/syllabus.md`.**
5. **Archive, never delete.** Move superseded public pages to `archive/`.
6. Another instructor may be working at the same time. Run `git fetch` and check open PRs before you start.

## Setting up on a new computer

```bash
git clone https://github.com/depasquale-lab/BE559.git
cd BE559
python3.10 -m venv .venv && source .venv/bin/activate   # .venv/ is gitignored
pip install jupyter-book==1.0.2 numpy scipy matplotlib
jb build .
python tools/check_book.py
```

- Version 1.0.2 matters: Jupyter Book 2 uses a different format and will not build this book.
- Pushing needs write access to `depasquale-lab/BE559`. If a push is refused, ask Brian to add the person's GitHub account.
- `lectures/pdf_src/` and `homework/_src/` are gitignored, so a fresh clone does not have them. They hold copies of the original slides and homework. The originals are in Drive.

## Connecting to Google Drive

Course materials from past years (slides, homework, notebooks) are in the Drive folder **`BE559_Data Science`**, owned by Mike and shared with Brian. It is private. Do not put its link in this repository.

1. The person connects Google Drive in Claude's settings, under Connectors, and signs in with the Google account that can open that folder. Only they can do this step.
2. Start a new session if the Drive tools do not appear. Search Drive for `BE559_Data Science`, or ask the person to paste the folder's link.
3. Folders are organized by year (2023 onward), each with lectures and homework. List a folder's contents, then read or download only what you need.

When using it:

- **Treat Drive as read-only.** Do not edit, move, or share anything in it unless asked.
- It also holds exams, a question bank, solutions, and grades. Do not open those for book work.
- **A folder named "Public" is not automatically safe to publish.** Some walkthrough notebooks contain working code for current homework problems. Compare with the current homework first, and ask if they overlap.
- Use the newest version. Check the modified date, and look for `V2`, `V3`, or `(1)` in the name.
- Download to a temporary folder outside this repository.

If the connector is not available, the person can download the files and give you the folder path.

## How to do common tasks

**Turn slides into a lecture page**
1. Find the PDF. Most slides are handwritten, so extracted text is empty or poor: render the pages to images (e.g. `pdftoppm -r 110 -png`) and read them.
2. Write `lectures/LectureN.M.md`. Match the existing pages: a `# Lecture N.M: Title` heading, short bullet-style notes, `##` sections, and `$$` math.
3. Check the math as you go, and work any numerical example. The slides contain slips. Fix them in the page, and tell the person what you changed.
4. Figures: draw our own in `lectures/figures/make_figures.py`, or describe the figure in words (`> **Figure:** ...`). Do not copy figures from textbooks or websites.
5. Add the page to `_toc.yml` under its module.

**Add or replace slide PDFs:** look at every page first, for homework solutions, exam questions, student names, and grades. Save the file as `lectures/slides/LectureN.M.pdf` and add `**Lecture slides:** [PDF](slides/LectureN.M.pdf) (Spring YYYY)` under the page title. Files stay in git history permanently, so do not add large files repeatedly.

**Add or change a figure:** edit the function in `lectures/figures/make_figures.py`, run `python lectures/figures/make_figures.py <name>`, and look at the PNG. All data in these figures are simulated, and captions say so.

**Update a homework**
1. Start from the student version, never from a solution file with the answers removed.
2. Join the parts into one `homework/HWN.ipynb`: `## Homework N.M (points)` for parts, `### Part K` below that.
3. Replace every student cell with `# Your code here`. Keep an output only if the text tells students to match it. Keep the existing 🚩 callouts.
4. Run `python tools/check_book.py --clean homework/HWN.ipynb`. Colab saves the names and user IDs of everyone who ran a cell, and this strips them.
5. Read every remaining code cell and output yourself, to be sure that none is a solution. The script cannot tell.

**Before every PR:** `jb build .` with no warnings, `python tools/check_book.py` with no errors, and open the changed pages to look at the math and figures.

## Current state (December 2026)

All five modules have lecture notes and homework. The latest round of work, on branch `add-modules-2-4-5-notes`:

- Added Lectures 2.1–2.5 (transcribed from handwritten slides), 4.1–4.7 and 5.1–5.3 (from written course notes), and 3.3 (from slides from an earlier year).
- Added 20 original figures and the script that draws them.
- Added the gradient descent walkthrough under Module 2.
- Rebuilt Homework 4 from its newest version. It now has 4 parts. The previous version is `archive/HW4-spring2026.ipynb`.
- Turned on `myst_dmath_double_inline` in `_config.yml`, so `$$...$$` in the middle of a sentence renders correctly in every homework.
- Stripped Colab names and user IDs from every homework notebook. Older commits still contain them.
- Added this file and `tools/check_book.py`.

That branch was merged in December 2026. After it, on branch `spring-2027-syllabus`:

- Updated the syllabus for Spring 2027. The schedule now appears only there. Lecture 1.1a links to it.
- Added review questions for Modules 4 and 5 (`modules/moduleN_review.md`). Their answers are private and must not be added.

On branch `slide-drawings`: added 21 figures to Modules 2, 4, and 5, redrawn from the handwritten slides with `make_figures.py`.

On branch `slide-pdfs`: added the lecture slides as PDFs in `lectures/slides/`, with a link at the top of each lecture page. Modules 1–4 are from Spring 2026 and Module 5 is from Spring 2025. No 2026 slides for 3.3 or Module 5 were found in Drive. Added afterwards: 1.6 (Spring 2026) and 3.3 (Spring 2024), each with one page removed. The originals show the Homework 1 plot (1.6, page 5) and work through Homework 3.1 (3.3, last page). Do not replace these two files with the originals.

On branch `fix-lecture-errors`: fixed the errors found in an audit of all 27 lecture pages. They are in the list below.

On branch `ridge-slopes-figure`: added a second row to the ridge penalty figure in Lecture 2.2, showing that the two slopes balance at the minimum.

When merging several PRs, wait for each one to finish publishing before merging the next. Otherwise the `deploy-book` run can fail. If it does, rerun it.

Check `git log` and the PR list to see whether the latest branch has been merged.

### Corrections made to the source material

The pages differ from the original slides and notes here, on purpose. Please fix the slides to match, or say if you disagree.

- **1.1:** a discrete variable has countably many values, not finitely many.
- **1.2:** the z-score example is $N(-2, 0.25)$, not $N(-2, 0.5)$. The central limit theorem no longer says that $X$ is normal.
- **1.4:** the $1/N$ variance is below $\sigma^2$ on average, not always. The t-test's assumptions hold exactly only for normal data. The paired $H_0$ is $\mu_D = 0$.
- **1.5:** tests are about $\mu$, not $\bar{x}$. The sign test and Mann-Whitney p-values are labeled one-tailed, with two-tailed values added. Mann-Whitney's $H_0$ is equal distributions.
- **1.6:** the bootstrap interval is about $[0.23, 1.46]$. The slide's upper end, 1.4256, could not be reproduced.
- **3.1:** $Wx^T$ is a distance only if $W$ has length 1. $w_0$ is a number, the projection of the midpoint.
- **3.2–3.3:** $P(C_1 \mid x) = \sigma(a)$. LDA's $y$ has the opposite sign, so $a = -y$ (equal priors). The model extends to many classes with the softmax.
- **3.4–3.5:** the k-means derivative has a minus sign. $P(\text{cluster} \mid x)$ is not itself a normal density.
- **2.1–2.2:** the gradient has one entry per weight ($P \times 1$, not $N \times 1$). With an intercept, $X$ is $N \times (P+1)$. The ridge penalty is $\frac{\lambda}{2}\lVert w\rVert^2$, so that its gradient is $\lambda w$. The penalty is called $\lambda$ everywhere, because $\alpha$ is the learning rate.
- **2.3–2.4:** the Gaussian exponent has $2\sigma^2$. The log-posterior terms are negative, and $\lambda = \sigma^2/\alpha^2$. Correlation divides by standard deviations, not variances.
- **2.2:** the ridge minimum is where the slopes cancel, not where the loss and penalty curves cross.
- **4.1:** PSA is the outcome in the prostate data, not a predictor.
- **4.4:** covariance is correlation times both standard deviations. LDA keeps all class information only for Gaussian classes with equal covariance. The slide's claims that 3 classes cannot be projected to 1-D, and that there are $D-(K-1)$ meaningful directions, are wrong.
- **4.5:** ridge shrinks low-variance directions the most. The slide's $\beta_{\text{PLS}} = \sum_m w^m\beta_m$ ignores deflation.
- **4.6:** PCA's directions are fixed by variance; only PPCA and FA have the rotation ambiguity. FA has no closed form, but EM is not the only way to fit it.
- **4.4:** reducing with PCA before LDA can discard useful class information. The notes said it could not.
- **4.5:** the ridge objective has $\frac{1}{2}$ on the squared error, to match its solution.
- **4.7:** the GMM covariance update uses the *new* mean. The prior on $\Sigma_k$ is inverse-Wishart. PPCA has a closed-form solution, so it is no longer listed as intractable.
- **5.1:** the perceptron is dated 1958, and claims about AlexNet's GPU and how long backpropagation went unused were softened.
- **5.1:** in the computational graph example, the derivative of $\tanh(e)$ is $1 - \tanh^2(e)$. The slide has $1 + \tanh(e)$.
- **5.1–5.2:** the slides write gradient descent with a plus sign, and leave the square out of the MSE.
- **5.1:** NumPy arrays are not limited to 2-D.
- **5.2:** universal approximation needs a closed and bounded domain.
- **5.3:** the forget gate was added to the LSTM in 2000.
- **5.2:** in more than one dimension, a single hidden unit makes a step along one direction, not a localized bump.
- **5.3:** the LSTM paper is 1997. VGG16's 92% is top-5 accuracy. The CNN and MLP parameter comparison was redone.

### Textbook readings

Each Module 2 and Module 4 lecture starts with a **Reading** list of section numbers from Bishop and from Hastie, Tibshirani, and Friedman. The numbers were checked against each book's table of contents. Modules 1, 3, and 5 do not have these lists yet.

## Open decisions

- **Syllabus:** `appendix/syllabus.md` is for Spring 2027. Lecture and homework dates were checked against BU's academic calendar. Still to confirm: recitation and programming help times and rooms (carried over from 2026; the lecture time and room are from the registrar), the final exam slot (May 4, 3–5pm is based on the 2026 exam schedule, because BU has not published 2027), the TA's email, and a due date for Homework 5 (never listed). The draft in Drive still has 2026 headings and due dates.
- **Homework 4.3** has two sections labeled "Part 5" (as in the original).
- **Figures in Modules 1 and 3:** most are descriptions in words. They could be drawn with `make_figures.py`.
