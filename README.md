# autoprot

[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg)](https://www.python.org/)
[![made-with-r](https://img.shields.io/badge/Made%20with-R-1f425f.svg)](https://www.r-project.org/)
[![made-with-sphinx-doc](https://img.shields.io/badge/Made%20with-Sphinx-1f425f.svg)](https://www.sphinx-doc.org/)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
![Mastodon Follow](https://img.shields.io/mastodon/follow/109993892962152197?domain=https%3A%2F%2Fmstdn.science&style=social)
![Bluesky Follow](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpublic.api.bsky.app%2Fxrpc%2Fapp.bsky.actor.getProfile%2F%3Factor%3Dwarscheidlab.bsky.social&query=%24.followersCount&style=social&logo=bluesky&label=Follow%20%40warscheidlab.bsky.social)

[![Website shields.io](https://img.shields.io/website-up-down-green-red/http/ag-warscheid.github.io/autoprot/)](https://ag-warscheid.github.io/autoprot/)
[![DOI:10.1101/2024.01.18.571429](http://img.shields.io/badge/DOI-10.1101/2024.01.18.571429-blue.svg)](https://doi.org/10.1101/2024.01.18.571429)

## Description

autoprot streamlines and simplifies proteomics data analysis from preprocessing to visualisation.

Its main features are:
- Works with [Pandas dataframes](https://pandas.pydata.org/)
- Is modularised so that only a required submodule can be loaded for a certain task
- Connects with established [R](rhttps://r-project.org) functions for advances bio-statistical analysis
- Supports interactive visualisations made with [Plotly](https://plotly.com/)

![logo.png](logo.png)

## Installation

- Generate a new python environment using [anaconda](https://conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html)
or [pip](https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/).
- Download or clone autoprot
  - If you clone the repository, make sure to include the dependencies as submodules (example below)

```
git clone --recurse-submodules https://github.com/ag-warscheid/autoprot.git
```

- If you happen for some reason to forget the submodules, you can still add them later

```
git submodule update --init --recursive
```

- Install autoprot to your Python env using

```
cd autoprot
pip install .
```
- Next you need to install R. Please follow the instructions from the [R manual](https://cran.r-project.org/index.html) and install R to a custom location
  - On Linux you could typically do

```bash
wget https://cran.r-project.org/src/base/R-4/R-4.5.3.tar.gz
tar -xzf R-4.5.3.tar.gz
cd R-4.5.3
./configure
make
```

- R is only required for the functions that use the R backend; all other functionality works without R. Note that the vsn normalization and the limma moderated t-test can also be run with a pure Python backend (`backend='py'` instead of the default `backend='R'`) via the [vsn package](https://pypi.org/project/vsn/) (`pip install autoprot[vsn]`) and the [limma_py package](https://github.com/wd1566/limma_py) (`pip install autoprot[limma]`), which reproduce the R results closely and need no R installation. For complete data the limma results are identical up to floating-point precision. With missing values the two backends differ slightly because limma_py does not implement limma's unequal-degrees-of-freedom variance moderation. Configure the path to your Rscript executable in one of the following ways (highest precedence first):
  - From Python: `autoprot.set_r_path("/path/to/Rscript")`
  - Via the `AUTOPROT_R` environment variable (convenient for e.g. `uv run`): `AUTOPROT_R=/path/to/Rscript uv run python my_script.py`
  - With an `autoprot.conf` file in the autoprot package directory. This file is generated the first time an R-backed function is used. Set the `R` variable to your Rscript executable; `RFUNCTIONS` should point to the `RFunctions.R` file from autoprot.
- You can now either try to start using autoprot (it will automatically install required R packages) or manually trigger the install (recommended).
  - For this open your R console and start Functions.R with Rscript

```
C:\Users\User\Documents\R\R-4.1.3\bin\Rscript.exe RFunctions.R
```

- You can now start with e.g. with the example notebook [01_ap-ms.ipynb](examples%2F01_ap-ms.ipynb) provided with autoprot.
- A more detailed description of the installation can be found in [the documentation](https://ag-warscheid.github.io/autoprot/installation.html).

## Documentation
Please find the full documentation including function references at https://ag-warscheid.github.io/autoprot/installation.html.

## Contribution
If you want to contribute to the code or found a bug, please feel free to submit an issue or a pull request to https://github.com/ag-warscheid/autoprot. 
