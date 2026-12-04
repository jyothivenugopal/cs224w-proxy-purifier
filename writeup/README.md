# Project writing

The [technical report](final-report.tex) supplements the team’s Mode 3 contribution. For the course, submit the private Medium draft URL, the Medium account name, and the upstream PyG pull request. Edit [the blog post](medium-post.tex) for the tutorial. Both are LaTeX sources. The report includes its result sections from [report/](report/). Read the compiled [blog PDF](medium-post.pdf) or [report PDF](final-report.pdf) to review a change. The proposal and milestone are earlier submissions.

The blog draws four code listings from [the runnable lesson](medium/short_lesson.py). Edit the Python file when the lesson changes. Adjust the listing line ranges in the article if lines move. The [ogbn-arxiv loader](medium/load_arxiv.py) supplies the public-data example. The remaining code lives in the article.

## Build a PDF

From the repository root, run these commands with Tectonic installed.

```sh
cd writeup
tectonic final-report.tex
tectonic medium-post.tex
```

Both commands refresh the matching PDF previews. The sources also use standard pdfLaTeX packages. Run `pdflatex` twice for cross-references. For Overleaf, upload the repository with the folder structure intact. Set the report or blog as the main document. If your project requires a root-level `main.tex`, give it one line, such as `\input{writeup/medium-post.tex}`.

## Transfer the blog to Medium

Run Pandoc from `writeup/` to export the text, equations, and code listings. The Markdown copy is for transfer. Make future edits in the LaTeX source.

```sh
pandoc --from=latex --to=gfm --wrap=none medium-post.tex -o /tmp/medium-post.md
```

Paste the text into a private Medium draft. Use native code blocks for the listings. Upload the [method figure](medium/method.png) and [results figure](../experiments/results/arxiv-trinity-2026-12-01/paired-accuracy.png) above their captions. Each figure has suggested alt text in the LaTeX source. Check that the editor preserves indentation before sharing the draft with course staff.

Medium has no native LaTeX renderer. Upload the [equation image](medium/proxy-equation.png) in section 2 or use a supported math embed. Copy the alt text from the comment above the equation in [the article source](medium-post.tex). It describes how the model adds a correction to each output feature. [Medium’s story editor guide](https://help.medium.com/hc/en-us/articles/215194537-Using-the-story-editor)
