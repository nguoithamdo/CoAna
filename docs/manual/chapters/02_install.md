# Installing CoAna

## Requirements

CoAna needs Python 3.10 or newer and runs on Linux, macOS and Windows. The contact engine, CoAnaPure, needs only NumPy; everything else is optional and the commands that need an optional package say so when it is missing.

| Package | Needed for |
|---|---|
| numpy, pandas | everything |
| matplotlib | every figure, and the HTML report |
| networkx | contact-network measures, the small-world index, GEXF export |
| scipy | the statistical tests of `converged` and `survival` |
| MDAnalysis | the alternative contact engine, and trajectory formats CoAnaPure does not read |
| plotly | the interactive timeline page |

## Installing

```console
$ pip install coana
```

To install the optional extras as well:

```console
$ pip install "coana[full]"
```

To work from the source tree:

```console
$ git clone https://github.com/nguoithamdo/CoAna.git
$ cd CoAna
$ pip install -e ".[full]"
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
