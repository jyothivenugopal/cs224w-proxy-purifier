# Project writing

The [technical report](final-report.tex) supplements the team’s Mode 3 contribution. For the course, submit the private Medium draft URL, the Medium account name, and the upstream PyG pull request. Edit [the blog post](medium-post.tex) for the tutorial. Both are LaTeX sources. The report includes its result sections from [report/](report/). Read the compiled [blog PDF](medium-post.pdf) or [report PDF](final-report.pdf) to review a change. The proposal and milestone are earlier submissions.

The blog draws its teaching examples from [the runnable lesson](medium/short_lesson.py). Edit the Python file when the lesson changes. Adjust the listing line ranges in the article if lines move. The [ogbn-arxiv loader](medium/load_arxiv.py) supplies the public-data example. The [notebook](medium/short_lesson.ipynb) contains the same lesson and checks the saved counts for all ten runs. If the lesson changes, update its notebook cells and run them in order.

## What the blog should teach

Write for someone who knows PyTorch and is new to graphs. Follow one paper from its abstract and citations to a subject prediction. By the end, readers should know how to test whether a text teacher helped their graph classifier.

| Mode 3 blog criterion | Where to spend the space |
| --- | --- |
| Motivation and method (10 points) | Open with why an abstract might add information beyond citations. Use the diagram to show when the model needs the text. Explain what the proxy, correction and loss each do. |
| Implementation (10 points) | Walk through the four numbered sections. Explain how PyG stores citations, which papers supply training targets, what gets frozen and how to make a prediction. |
| PyG code snippets (5 points) | Pair each step with code the reader can run. Use the small CPU example first. Let readers switch off KL or change the graph model and compare outputs. |

Close the main tutorial with the ogbn-arxiv plot. The classifier on the original graph vectors won all ten paired runs. Adding KL helped the purifier in all ten comparisons with KL switched off. Keep the full data setup optional. Put the Cora, WikiCS and RelBench comparisons in the [technical report](final-report.tex). The course suggests a roughly ten-minute read. [Course instructions, sections 3.4 and 6](https://docs.google.com/document/d/1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ/edit) · [Official grading rubric, Project 3](https://docs.google.com/document/d/1ge_KFb3BxPFRYFKUy5WrUjRLrgOHEGQxzMYxts_mpS0/edit)

Two posts from the course publication show the format. The [GLEM tutorial](https://medium.com/stanford-cs224w/a-tutorial-on-learning-text-attributed-graphs-with-pyg-7d9e7f8cc225) links its Colab near the byline and compares text and graph baselines. The [TokenGT tutorial](https://medium.com/stanford-cs224w/pyg-implementation-tokengt-e4aa74dc867b) shows readers how to use the authors’ contribution before it explains the code.

## Run the reader examples

Readers can copy the full CPU example and the ten-pair score check from the post without a GitHub account. The appendix needs PyTorch and PyG. The score check uses Python alone.

The [GitHub notebook](medium/short_lesson.ipynb) requires team repository access. Download it, open it in Jupyter or Colab, and run all five cells. Coauthors can also make a ZIP with the project modules, runnable examples, notebook and per-seed counts. Run this from the repository root.

```sh
git archive --format=zip --prefix=cs224w-reader/ --output=/tmp/cs224w-reader.zip \
  cdbdc1ef6cd9cc50404a4f7b09edb363a4aa600d -- \
  proxy_purifier knowledge_compression_loss examples/proxy_purifier.py \
  writeup/medium/short_lesson.py writeup/medium/short_lesson.ipynb writeup/medium/load_arxiv.py \
  experiments/results/arxiv-trinity-2026-12-01/per_seed.csv
```

Open a terminal in the extracted `cs224w-reader` folder. Copy the lesson beside the two package folders.

```sh
cp writeup/medium/short_lesson.py .
```

Run the two blocks from section 3 there. Uncomment the two package imports to use the project implementation. Run `python -m examples.proxy_purifier` to try it with precomputed vectors.

## Build a PDF

From the repository root, run these commands with Tectonic installed.

```sh
cd writeup
tectonic final-report.tex
tectonic medium-post.tex
```

Both commands refresh the matching PDF previews. The sources also use standard pdfLaTeX packages. Run `pdflatex` twice for cross-references. For Overleaf, upload the repository with the folder structure intact. Set the report or blog as the main document. If your project requires a root-level `main.tex`, give it one line, such as `\input{writeup/medium-post.tex}`.

## Transfer the blog to Medium

From the repository root, run these commands to make one HTML file with the article, code, and three embedded PNGs. We tested the export with Pandoc 3.10.1. Edit the LaTeX source for future revisions.

```sh
cd writeup
pandoc --from=latex --to=html5 --standalone --embed-resources \
  --syntax-highlighting=none --metadata pagetitle="CS224W tutorial" \
  --lua-filter=medium/export-medium.lua medium-post.tex -o /tmp/medium-post.html
```

1. Open `/tmp/medium-post.html` in a browser.
2. Copy the rendered article into an unpublished Medium draft.
3. If code loses its formatting, paste it into a native Medium code block.
4. Upload the [method diagram](medium/method.png), [equation](medium/proxy-equation.png), and [results chart](../experiments/results/arxiv-trinity-2026-12-01/paired-accuracy.png) where they appear in the preview.
5. Copy each caption from the preview and each image’s alt text from the comments in the [LaTeX source](medium-post.tex).
6. Open the draft preview and check the notebook link, the appendix reference, and the indentation in the code.

The export uses each original figure caption and its alt text from the LaTeX source. Keep a single copy of each figure in the draft. If the appendix link loses its target in Medium, point readers to the appendix by heading. [Medium’s editor guide](https://help.medium.com/hc/en-us/articles/215194537-Using-the-story-editor) · [Medium’s code-block guide](https://help.medium.com/hc/en-us/articles/35756844492439-Using-code-blocks-and-inline-code)
