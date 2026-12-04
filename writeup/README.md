# Project writing

The [technical report](final-report.tex) supplements the team’s Mode 3 contribution. For the course, submit the private Medium draft URL, the Medium account name, and the upstream PyG pull request. Edit [the blog post](medium-post.tex) for the tutorial. Both are LaTeX sources. The report includes its result sections from [report/](report/). Read the compiled [blog PDF](medium-post.pdf) or [report PDF](final-report.pdf) to review a change. The proposal and milestone are earlier submissions.

The blog draws its teaching examples from [the runnable lesson](medium/short_lesson.py). Edit the Python file when the lesson changes. Adjust the listing line ranges in the article if lines move. The [ogbn-arxiv loader](medium/load_arxiv.py) supplies the public-data example. The remaining code lives in the article.

## What the blog should teach

Write for someone who knows PyTorch and is new to graphs. Follow one paper from its abstract and citations to a subject prediction. By the end, readers should know how to test whether a text teacher helped their graph classifier.

| Mode 3 blog criterion | Where to spend the space |
| --- | --- |
| Motivation and method (10 points) | Open with why an abstract might add information beyond citations. Use the diagram to show when the model needs the text. Explain what the proxy, correction and loss each do. |
| Implementation (10 points) | Walk through the four numbered sections. Explain how PyG stores citations, which papers supply training targets, what gets frozen and how to make a prediction. |
| PyG code snippets (5 points) | Pair each step with code the reader can run. Use the small CPU example first. Let readers switch off KL or change the graph model and compare outputs. |

Close the main tutorial with the ogbn-arxiv plot. The classifier on the original graph vectors won all ten paired runs. Adding KL helped the purifier in all ten comparisons with KL switched off. Keep the full data setup optional. Put the Cora, WikiCS and RelBench comparisons in the [technical report](final-report.tex). The course suggests a roughly ten-minute read. [Course instructions, sections 3.4 and 6](https://docs.google.com/document/d/1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ/edit) · [Official grading rubric, Project 3](https://docs.google.com/document/d/1ge_KFb3BxPFRYFKUy5WrUjRLrgOHEGQxzMYxts_mpS0/edit)

Two posts from the course publication show the format. The [text-attributed graphs tutorial](https://medium.com/stanford-cs224w/a-tutorial-on-learning-text-attributed-graphs-with-pyg-7d9e7f8cc225) links the notebook near the byline and compares what text and graph inputs can predict. The [TokenGT tutorial](https://medium.com/stanford-cs224w/pyg-implementation-tokengt-e4aa74dc867b) shows how to use the authors' contribution before it explains the internals. Our [companion notebook](medium/short_lesson.ipynb) runs the small example and checks the published counts. When you prepare the Medium draft, check the notebook link with the same access a course reader will have.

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
