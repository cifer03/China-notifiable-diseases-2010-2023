# National trends, seasonality, and provincial variation in notifications of 17 infectious diseases in mainland China, 2010–23: an ecological study

Analysis and figure code for an ecological study of 17 notifiable diseases in mainland China (2010–23). The study compares annual reporting across provinces, national seasonal profiles, and provincial environmental associations across levels of health-service resources.

## Installation

The tested environment was Python 3.12.14 on Linux. From the repository root, create and activate a virtual environment, then install the dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the submission figures and appendix

This repository distributes code. Running it requires the matching aggregate CSV inputs and archived estimates. The separate input bundle preserves the expected paths. Extract its contents into the repository root and run the following command.

```sh
python reproduce.py
```

The entry point validates input hashes, redraws the three main figures, regenerates the monthly values displayed in figure 2 and builds the 37-page appendix. The figure PDFs and PNGs are written to `plot/`, the complete appendix to `Appendix.pdf`, and supplementary figure files to `Appendix/`. Run in a working copy because generated outputs can be replaced.

| Output | Data and calculations |
|---|---|
| Figure 1 | Annual sums of corrected national monthly counts, indexed to each disease’s 2017–19 annual mean |
| Figure 2 | Harmonic models refitted for each disease in two 36-month windows, archived shape tests and amplitude intervals, and observed 2023 profiles |
| Figure 3 | Archived provincial interaction estimates and the extended-window scarlet fever comparison |
| Appendix | Selected results from the archived supplementary CSVs, including all-disease quarterly shares |

## Additional analysis scripts

Commands below run from the repository root after unpacking the matching inputs. They write to the working copy. Run the figure and appendix workflow first if reproducing the archived submission display.

```sh
python Appendix/seasonal_screen.py plot/source
python Appendix/all_outcomes.py
python Appendix/quarter_shares.py
python Appendix/weight_check.py
python Appendix/period_check.py
python Appendix/resource_window.py
```

These scripts cover seasonal shape tests, seasonal amplitude and geographical coverage, quarterly shares, population weighting, the pandemic-period interaction check and the extended health-resource window. Supporting model and plotting functions are under `plot/source/` and `Appendix/analysis_inputs/`. The figure build uses archived estimates for several comparisons, including the exposure-product sensitivity analysis. Historical import routines refer to upstream source workbooks outside this repository. The release starts from harmonised tables and does not rebuild all environmental grids or re-extract yearbook pages.

## Inputs

`INPUTS.sha256` lists relative paths and SHA-256 hashes for the reference inputs. National counts are disease-month observations and include source links. Provincial notification rates are per 100 000 residents. A province-year denotes one jurisdiction in one reporting year. Fitted results and interval bounds retain their source precision. Data redistribution and repository licensing are author decisions.
