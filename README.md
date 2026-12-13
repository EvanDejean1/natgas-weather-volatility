# Can Last Week's Weather Forecast Natural Gas Volatility? Evidence from Henry Hub, 2008-2026

Semester project, Advanced Data Analytics, HEC Lausanne, Autumn 2026.
Author: Evan Dejean.

This project tests whether the temperature anomalies of fifteen large US cities in week t
help to forecast the volatility of the Henry Hub natural gas spot price in week t+1,
before and after the start of US LNG exports in 2016. The answer is negative: past
volatility forecasts next week's volatility well, but the weather adds nothing out of
sample. After 2016, cold is associated with higher volatility in the same week only.

- Paper: [`paper.pdf`](paper.pdf)
- Video presentation: to be added

## Repository structure

```
code/
  01_get_data.ipynb    downloads the gas prices (FRED) and the temperatures (Open-Meteo)
  02_clean.ipynb       builds the weekly table: volatility and temperature anomalies
  03_model.ipynb       tuning, out-of-sample forecasts, spike classification,
                       same-week regressions, robustness checks
  04_figures.ipynb     draws the figures and writes the LaTeX tables of the paper
  helpers.py           functions used by 03_model.ipynb
data/
  raw/                 temperatures_cities.csv (the price file is downloaded, see below)
  processed/           weekly.csv (981 weeks, volatilities and anomalies, no price)
results/               all results as CSV files, written by 03_model.ipynb
figures/               figures of the paper (PDF and PNG), written by 04_figures.ipynb
tables/                tables of the paper (LaTeX), written by 04_figures.ipynb
paper.pdf              the paper
requirements.txt       exact versions of the Python libraries
```

## How to run

1. Clone the repository and install the libraries:
   `pip install -r requirements.txt`
2. Run the four notebooks in order, each from top to bottom
   (Kernel > Restart Kernel and Run All Cells):
   `01_get_data`, `02_clean`, `03_model`, `04_figures`.
   Each notebook only reads the files written by the previous one.

Notebook 01 needs an internet connection. The study period is fixed in the code
(1 January 2008 to 31 October 2026), so re-running the notebooks gives the same results.
The random forests use a fixed seed (42).

## Run time and resources

Measured on Nuvolos (JupyterLab 4.5, Python 3.12.12, one CPU):

| Notebook       | Run time   | Main cost                                           |
|----------------|------------|-----------------------------------------------------|
| 01_get_data    | about 5 min | download of 15 temperature series (pauses between cities and after the service's rate limit) |
| 02_clean       | about 12 s |                                                     |
| 03_model       | about 7 min | tuning of the random forests by time-ordered validation |
| 04_figures     | about 15 s |                                                     |
| Total          | about 13 min |                                                   |

No GPU is needed. The data are small (under 10 MB in total).

## Data sources and licences

- **Henry Hub natural gas spot price**, daily, series DHHNGSP, U.S. Energy Information
  Administration, retrieved from FRED, Federal Reserve Bank of St. Louis:
  https://fred.stlouisfed.org/series/DHHNGSP.
  FRED marks this series as copyrighted, so the price file is **not** stored in this
  repository: `01_get_data.ipynb` downloads it to `data/raw/henry_hub_spot_daily.csv`,
  which is excluded by `.gitignore`.
- **Daily mean temperatures**, ERA5 reanalysis (Hersbach et al., 2020), obtained through the
  Open-Meteo Historical Weather API: https://open-meteo.com/.
  Weather data by Open-Meteo.com, licensed under CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/). Contains modified Copernicus Climate
  Change Service information.

## Licence

The code is released under the MIT licence (see `LICENSE`). The MIT licence covers the code
only, not the data, which keep the licences of their sources listed above.

## Use of AI tools

Claude (Anthropic) was used to write and debug the code, to draft and revise the paper, and
to review the project against the course requirements. The details are given in the
appendix of the paper.