# Solar site assessment for West Africa

Which of three West African locations is the best place for a solar plant, how sure can we be, and how much output is lost to dust? This project answers those questions for a solar developer (the brief names MoonLight Energy Solutions) from 1.6 million one-minute ground measurements in Benin, Togo and Sierra Leone.

**Answer.** Malanville (Benin) and Dapaong (Togo) are the strong candidates. Both would produce clearly more than Bumbuna (Sierra Leone), and the ranking holds for every plant design tested. Malanville gets more sun than Dapaong, but its lead in output is within the uncertainty of a single measured year. Washing panels every two weeks instead of monthly in the dusty season matters about half as much as choosing between those two sites.

| Site | Sunlight (GHI), kWh/m² a year | Diffuse share | Simulated output, kWh per kWp a year | Lost to dust |
|---|---:|---:|---:|---:|
| Malanville, Benin | 2,119 | 48% | 1,597 | 3.3% |
| Dapaong, Togo | 2,031 | 50% | 1,545 | 2.0% |
| Bumbuna, Sierra Leone | 1,791 | 57% | 1,372 | 1.9% |

![Annual sunlight by site](reports/figures/annual_resource.png)

## Business questions

| Question | For whom | Finding |
|---|---|---|
| Where should the next plant go? | Investment team | Malanville or Dapaong. Bumbuna yields 14% less than Malanville. |
| Is the difference real or just weather? | Investment team | Both beat Bumbuna (adjusted p < 0.001). Malanville against Dapaong is unresolved for output: +0.14 kWh per kWp a day, 95% interval −0.02 to +0.27. |
| When is output lowest? | Grid and storage planners | August at Malanville and Bumbuna, September at Dapaong. Bumbuna's August is a third below its best month. |
| How often should panels be washed? | Operations | At Malanville dust costs up to 0.5% of output per day in March. Washing every 14 days instead of 30 saves an estimated 24 kWh per kWp a year there, nearly all from November to April. |

## Recommendations

1. Shortlist Malanville and Dapaong, and let land, grid connection and tariffs decide between them. The measurements alone do not.
2. Plan for more frequent washing from November to April, and little or none in the rainy season at the two northern sites. Compare the saving above with the local price of a wash.
3. Before financing, extend the study to several years. One year cannot show how much output varies from year to year.

## Data

One-minute measurements of global (GHI), direct (DNI) and diffuse (DHI) irradiance, two reference modules, temperature, wind, humidity and rain. Each station covers 365 days (525,600 rows) between August 2021 and October 2022.

- **Source:** World Bank / ESMAP measurement campaign for the West African Power Pool, by CSP Services GmbH, published on energydata.info for [Benin](https://energydata.info/dataset/benin-solar-radiation-measurement-data), [Togo](https://energydata.info/dataset/togo-solar-radiation-measurement-data) and [Sierra Leone](https://energydata.info/dataset/sierra-leone-solar-radiation-measurement-data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Download:** energydata.info blocks scripted downloads, so the pipeline fetches a [public copy on Kaggle](https://www.kaggle.com/datasets/elsabetyemane/10-academy-ai-mastery-week0). A test confirms that counts, means, spreads and extremes of all 17 columns equal the output saved in the original 2024 notebooks. The files have not been compared byte for byte with energydata.info.
- **Versioning:** SHA-256 checksums are in `configs/checksums.json`; a changed file stops the run. The daily tables in `reports/daily/` are derived from this data and carry the same licence.

## How it works

```mermaid
flowchart LR
    A[Download and<br>verify checksums] --> B[Schema and<br>clock checks]
    B --> C[Physical limits<br>by sun height]
    C --> D[Daily totals]
    C --> E[PV simulation]
    B --> F[Dust loss from<br>paired modules]
    E --> D
    F --> D
    D --> G[Site comparison<br>block bootstrap]
    G --> H[Results, figures,<br>dashboard]
```

**Quality control.** Readings are tested against [BSRN limits](https://bsrn.awi.de/) that depend on the height of the sun. A reading that breaks a limit is replaced from its neighbours if the gap is at most 15 minutes. Small negative values at night are a normal sensor offset and become zero. The three irradiance sensors are also checked against each other: they disagree in 0.1% to 0.2% of daylight minutes, but in 2.7% at Dapaong, mostly in the rainy season. All 365 days pass at every site.

**Output simulation.** [pvlib](https://pvlib-python.readthedocs.io/) turns the measurements into the output of a 12° south-facing fixed-tilt system: Hay-Davies transposition, Faiman cell temperature and the PVWatts model with 12.2% system losses before dust. The simulated in-plane sunlight was checked against the reference module on site: daily correlation 0.99 at all three, average error between −0.3% and +2.8%.

**Dust.** Both reference modules see the same sun. One falls behind through the dry season and jumps back to the same level on or near the first of the month at Malanville and Dapaong, so it is read as the module washed about monthly.

![Dust loss through the year](reports/figures/soiling.png)

**Comparison.** Minute readings are not independent, so testing hundreds of thousands of rows makes any difference look significant. Sites are compared on the same calendar days instead, months weigh equally, and 30-day blocks are resampled 5,000 times, with Holm correction for the three pairs. The tests include a simulation of this method on sites with identical climates, to check that it does not raise false alarms much above the intended 5%.

![Differences with intervals](reports/figures/differences.png)

![Output by month](reports/figures/monthly_yield.png)

There is no machine-learning model on purpose. The question is which site to choose, and one year of data answers that through measurement and simulation, not prediction.

## What changed from the original version

| Before | Now |
|---|---|
| Benin analysis was empty: removing rows with a blank `Comments` cell removed all 525,600 rows | The empty column is dropped, with a regression test |
| Readings beyond three standard deviations treated as errors. This would discard 2% to 10% of the sunlight, and none of those readings is physically impossible | Limits based on sun height |
| Three separate notebooks, no comparison between sites | One comparison with uncertainty |
| Data missing, absolute conclusions impossible to check | Verified download and one command |
| CI printed "Hello, world!" | Lint, types, tests and a container check |

The original notebooks are kept in `notebooks/original/`.

## Run it

Needs Python 3.11 or newer (tested on 3.12 and 3.13) and about 200 MB of disk for the data.

```bash
git clone https://github.com/abigiyaayele/SolarRadiationDataAnalysis.git
cd SolarRadiationDataAnalysis
make setup       # virtual environment with locked versions
make pipeline    # download, analyse, write reports/ (about a minute)
make test
make dashboard   # http://localhost:8501
```

The dashboard works straight after `make setup`, because the results are in the repository. With Docker:

```bash
docker build -t solar-potential .
docker run -p 8501:8501 solar-potential
```

![Dashboard](reports/figures/dashboard.png)

Site list, plant design and thresholds are in `configs/assessment.yaml`. To add a station, add its coordinates and file there.

## Project structure

```
configs/          settings and data checksums
src/solar_potential/
  download, load  verified download, schema
  quality         sun position, physical limits, cleaning
  energy          PV simulation
  soiling         dust loss and washing intervals
  aggregate       daily, monthly and annual totals
  compare         bootstrap comparison
  pipeline, cli   orchestration
  figures         charts
dashboard/        Streamlit app
notebooks/        walk-through, and the original notebooks
reports/          results, daily tables and figures
tests/
```

Main tools: pandas for the data, pvlib for solar physics, SciPy for the statistics, Streamlit and Plotly for the dashboard, and pytest, Ruff, mypy and GitHub Actions for quality.

## Tests

`make test` runs 48 tests: file and schema errors, physical limits, energy sums checked by hand, a known dust rate recovered from noisy data, the false-alarm rate of the comparison, complete runs on synthetic stations, and the dashboard. Three of them need the downloaded data and are skipped in CI.

## Limitations

- **One year.** The intervals cover day-to-day weather within the measured year, not a sunnier or cloudier year.
- **Three points, not three countries.** Each result describes one station.
- **Output is simulated.** No plant production was measured. Absolute values depend on the assumed losses; the ranking did not change with flat or 20° panels or with better or worse heat behaviour.
- **Dust.** The cleaning schedule is inferred from the data. The regularly washed module also gathers some dust, so losses are probably understated. The washing estimate assumes steady build-up; for a monthly wash it gives 35 to 44 kWh per kWp, against 26 to 54 measured.
- **Sensor accuracy** is not published in the files. A few percent is typical, similar to the gap between Malanville and Dapaong.

Next steps: add the second measured year and the other stations of the same campaign, compare with long-term satellite data, and add costs.
