# The CoAna manual

`CoAna_manual.pdf` is built from the chapters in `chapters/`, the scripts in `scripts/`
and the package itself. Nothing in it is typed by hand: every command is run while the
manual is built, its real output is captured, every figure is drawn from those runs and
checked for layout faults, and the command, Python and column references are generated
from the CLI, the docstrings and the files the examples produced. A command that fails,
a figure with overlapping text, or a build path that reaches the page stops the build.

## Building it

```console
$ pip install -e ".[full]"            # the package the manual documents
$ python docs/manual/build.py          # Markdown and PDF in docs/manual/_build
```

Options:

| Option | What it does |
|---|---|
| `--alpha-syn CACHE` | also draw the gallery's real-run figures from that cache |
| `--no-pdf` | stop after the Markdown (no pandoc or LaTeX needed) |
| `--work DIR` | build somewhere else (default `docs/manual/_build`) |
| `--keep` | keep the previous build directory instead of starting clean |

The PDF needs pandoc 3 and XeLaTeX with the Arial font; the Markdown does not.

## What is where

| Path | Contents |
|---|---|
| `chapters/*.md` | the text, in order, with placeholders for generated material |
| `scripts/make_demo_system.py` | the two demo trajectories every example runs on |
| `scripts/make_gallery.py` | one example of every figure CoAna draws, each audited |
| `build.py` | runs the examples, generates the references, assembles the PDF |
| `metadata.yaml` | page size, fonts and PDF settings |
| `_build/` | generated; not in version control |

## The placeholders

| Placeholder | Becomes |
|---|---|
| `{{run: name}}` | a command and the output it produced (`\| head=20` trims it) |
| `{{file: out/x.csv}}` | the contents of a file the examples wrote |
| `{{figure: name}}` | a figure from the gallery, with its caption |
| `{{include: cli_reference}}` | a generated reference section |
| `{{value: name}}` | a number the build measured |

Adding a command to the manual means adding it to the recipe in `build.py` and
referring to it by name; the output then cannot drift from the program.
