# njava-njts

**Multivariate time series analysis**, a package for [NJava](https://github.com/FredMukonda), the pure-Java econometrics
platform. It does in Java what the R package [MTS](https://cran.r-project.org/package=MTS) of Ruey S. Tsay does in R, with the
same function names, and follows the methods of his book *Multivariate Time Series Analysis: With R and Financial
Applications* (Wiley, 2014). R is not needed.

## Install

```java
xenoInstall("njts");
NJTS.guide();                    // the functions by task
example("njts", "njts_first");   // a first example, no internet needed
```

## A first model

```java
MtsData z = MtsData.read("gdp_per_person_africa.csv").cols("southafrica botswana zambia").log().diff().times(100);
ccm(z);                          // how do the series depend on each other's past?
VARorder(z, 5);
MtsModel m = refVAR(VAR(z, 1), 1.0);    // estimate, then drop weak coefficients
MTSdiag(m);                      // is anything left in the residuals?
VARpred(m, 5).plot();            // forecasts
VARirf(m, 8);                    // impulse responses
```

Every function prints a report with a reading in plain words and returns the result. `quiet(true)` switches the reports off.
Your own data: `MtsData.read("C:/Users/me/Documents/file.txt")` for a text or csv file, `MtsData.of(table)` for a table,
`MtsData.of("a b", x1, x2)` for arrays. A bare file name is also looked for in the folders below Documents whose name starts
with NJTS, and in the zip files there. A gap in the dates is reported.

## What there is

| task | functions |
|---|---|
| look at the data | `MTSplot` `ccm` `mq` `diffM` `VARMAcov` |
| VAR | `VARorder` `VARorderI` `VAR` `refVAR` `VARchi` `VARs` `BVAR` `GrangerTest` `VARpred` `VARirf` `FEVdec` |
| VMA and VARMA | `VMAorder` `Eccm` `VMA` `VMAe` `VMAs` `VARMA` `refVARMA` `sVARMA` `VARMApred` `VARMAirf` `VARMAsim`; `m.exact()` for the exact likelihood |
| structure | `Kronid` `Kronspec` `Kronfit` `SCMid` `SCMid2` `SCMfit` and their `ref...` versions |
| unit roots, cointegration | `adfTest` `urppTest` `coTest` `ECMvar1` `ECMvar` `relations` |
| explanatory variables | `VARXorder` `VARX` `VARXirf` `REGts` `Mlm` `tfm` `tfm1` `tfm2` |
| checks | `MTSdiag` `MCHdiag` `MarchTest` `archTest` `backtest` |
| missing values | `Vmiss` `Vpmiss` |
| volatility | `EWMAvol` `BEKK11` `dccPre` `dccFit` `mtCopula` `MCholV` `gogarch` `comVol` |
| factors and groups | `princomp` `factanal` `apca` `hfactor` `SWfore` `MBcluster` |

## Examples

`njts_first` and `njts_zambia` use World Bank data that come with the package. `njts_ch1` to `njts_ch7_volatility` follow the
sample code of the book, chapter by chapter. The data of the book are **not** in this repository: get them from the author's
web page and put them, zipped or not, in a folder below Documents whose name starts with NJTS.

## Checked against

The sample code of all seven chapters was run with NJTS and with MTS 1.2.1. VAR, order selection, error correction, VARX,
DCC, copula, Cholesky and factor models agree with MTS to the printed digits, except where listed here:

- **Higher likelihood.** Models with a moving average part are maximised without the search limits that MTS sets around its
  starting values. Where MTS stops at a limit, NJTS reaches a higher likelihood and other estimates (for example the seasonal
  model of housing, regressions with time series errors, BEKK).
- **Invertible models only.** NJTS keeps the moving average part invertible and says when it has a unit root. MTS can return a
  model that is not invertible.
- **Dropping weak coefficients.** When removing all weak coefficients at once is rejected by a likelihood ratio test, NJTS
  removes them one at a time, so it may keep more of them.
- **GO-GARCH** finds its independent components with its own algorithm; the components differ from those of R's `gogarch`.
- **Differences from MTS on purpose:** the root mean squared error in `VARpred` (parameter uncertainty), `Corner` from the third
  row on (MTS leaves out a term of the determinant), the penalties of `VARXorder` at p = 0, the constant term of the likelihood in
  `VMAe`, and the forecasts of `sVARMApred`, where MTS has a wrong sign.
- `ECMvar` counts the estimated cointegrating vector in AIC and BIC; the estimates are the same as in MTS.
- `urppTest` reports Z-alpha and Z-tau of Phillips and Perron. It does not report the test statistic of the intercept.
- `MBcluster` draws random numbers, so its results change with the seed, as they do in R.

Tests: `/open tests/run_tests.jsh` in the NJava console, 35 offline checks against numbers of R, closed forms and simulated data.

## Credits

Methods and function names: Ruey S. Tsay, *Multivariate Time Series Analysis* (Wiley, 2014), and the R package MTS by Ruey S.
Tsay, David Wood and Jon Lachmann (Artistic License 2.0). The Java code is an independent implementation written for NJava.
Data: World Bank, World Development Indicators (CC BY 4.0), see `data/README.txt`.
