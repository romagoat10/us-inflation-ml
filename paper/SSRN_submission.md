# SSRN submission: what to paste into each field

Upload file: `paper/US_Inflation_ML.pdf` (25 pages)

## Title
Is Machine Learning's Edge in Forecasting US Inflation Just the Base Effect?

## Author
Abayev Ramazan
Affiliation: Independent Researcher, Almaty, Kazakhstan

## Abstract (234 words, same as the paper)
Machine learning models often beat the random walk when forecasting 12-month inflation. Part of that gain needs no learning: at horizons shorter than a year, the monthly rates that will leave the 12-month window are already known. I call this the base effect and propose a benchmark, RW-B, that adds only this arithmetic to the random walk and estimates nothing. Because RW-B has no parameters, any model's gain over the random walk splits into a mechanical part and a learned part. In pseudo out-of-sample forecasts of US CPI inflation from 2000 to 2026 with the 126-series FRED-MD panel, under a design written down before the main run, RW-B alone is 20–35% more accurate than the random walk at 1 and 3 months, and it accounts for 99% of gradient boosting's gain in mean squared error at 1 to 6 months. Against RW-B, only 1 of 60 machine learning cells is significantly better, and that cell is not significant when the correction for multiple tests covers all cells. Trees that forecast monthly rates gain 10–17% over RW-B in some periods with revised data, but only 1 of 48 of these cells remains significant in a real-time test with 317 historical vintages, and linear models with the same inputs do about as well as the trees at 1 and 3 months. Comparisons of year-over-year inflation forecasts should include a benchmark that knows the base effect.

## Keywords
inflation forecasting, machine learning, base effect, forecast evaluation, random walk benchmark, FRED-MD, real-time data

## JEL codes
C53 (Forecasting Models; Simulation Methods)
E31 (Price Level; Inflation; Deflation)
E37 (Forecasting and Simulation: Models and Applications)
C45 (Neural Networks and Related Topics)

## Paper type / status
Working paper. Number of pages: 25. Date written: December 2026.

## Suggested subject networks / eJournals
Economics Research Network (ERN): Forecasting; Inflation; Econometric Modeling: Macroeconomics

## Code and data (optional "related link" field)
https://github.com/romagoat10/us-inflation-ml
