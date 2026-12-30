# Installing CoAna

## Requirements

CoAna needs Python 3.10 or newer and runs on Linux, macOS and Windows. `pip` brings in everything in the table below except MDAnalysis, so a plain install can run every command in this manual.

| Package | Needed for | Installed with CoAna |
|---|---|---|
| numpy, pandas | everything | yes |
| matplotlib | every figure, and the HTML report | yes |
| networkx | contact-network measures, the small-world index, GEXF export | yes |
| scipy | the statistical tests of `converged` and `survival` | yes |
| plotly | the interactive network pages of the Python interface | yes |
| MDAnalysis | the alternative contact engine, and trajectory formats CoAnaPure does not read | no (`pip install "coana[mdanalysis]"`) |

The contact engine CoAnaPure itself needs only NumPy, and reads PDB, GRO, TRR and XTC directly. `coana timeline` writes plain HTML and JavaScript and needs nothing beyond CoAna.

## Installing

```console
$ pip install coana
```

To add the MDAnalysis engine:

```console
$ pip install "coana[mdanalysis]"
```

To work from the source tree:

```console
$ git clone https://github.com/nguoithamdo/CoAna.git
$ cd CoAna
$ pip install -e ".[dev]"
```

## Checking the installation

{{run: version}}

The engine version is printed beside the package version because a cache records which engine wrote it.

The references for the methods CoAna uses are printed by the program itself, so a paper can cite what was actually used:

{{run: citations | head=22}}

## Getting help

Every command prints its own options:

```console
$ coana --help
$ coana lineage --help
```

Chapter 10 reproduces that help in full. The user guide on GitHub (`GUIDE.md`) is the same material in a form that can be read in a browser, and the issue tracker is at <https://github.com/nguoithamdo/CoAna/issues>.
