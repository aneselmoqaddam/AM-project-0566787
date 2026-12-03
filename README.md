# Project: Advanced Mathematics for Business & Technology


## Topic

In a global gaming market reaching \$213.9 billion in 2026 (Newzoo), player traffic sits at the center of many technical and business decisions. For engineering teams, quantifying daily and weekly load cycles helps with setting up cloud server auto-scaling to minimize peak-hour lag and outages while also cutting compute power to reduce costs when player count is low. Likewise, approximating how quickly the launch player count drops and the player floor tells studios when servers can scale down and when engagement has stabilized enough for timing content expansions (e.g., major patches, DLCs, etc.) or Steam sales to inject life back into the game or franchise and maximize return.

This project aims to investigate how mathematically predictable gaming player populations on Steam are across two different timescales: (1) whether Fourier analysis can extract and denoise the short-term hourly cycles of a live-service game (e.g., Counter-Strike 2), and (2) whether a first-order linear ODE can model the post-launch player decay and player count floor of a game release (e.g., Elden Ring).


## Data sources

All data in this project come from SteamCharts, a website that records live and historical player counts from Valve's official Steam Web API (`ISteamUserStats/GetNumberOfCurrentPlayers`). A python script `src/fetch_data.py` pulls time-series data using HTTP GET requests for [Counter-Strike 2 (AppID 730)](https://steamcharts.com/app/730/chart-data.json) and [Elden Ring (AppID 1245620)](https://steamcharts.com/app/1245620/chart-data.json). SteamCharts' 30-day hourly window moves forward constantly, so to ensure replicability of this project, the script saves CSV snapshots in `data/`. The snapshots used for this projects were recorded on December 2, 2026 at 18:15:47 UTC.


### Preprocessing

SteamCharts files mix three sampling intervals in one array: monthly history (600+ hours apart), a daily bridge (24 hours), and an hourly tail (roughly 1 hours). For Counter-Strike 2 (951 raw rows), I kept the last 720 hours (i.e., 30 days), looked at the hourly section and ran it through an AI to check for any discrepenties. Gemini AI spotted irregular polling in the data, with gaps ranging from 0.9631 to 1.0369 hours, and because a Discrete Fourier Transform assumes uniform timestamps, the series was first linearly interpolated onto a more suitable series with 1.0000-hour UTC invtervals. Then, The series was trimmed to $N = 672$ hours, which corresponds to four weeks from November 4 at 18:00 UTC to December 2 at 17:00 UTC (`data/cs2_hourly_clean.csv`, 758,078 average concurrent players; standard deviation of 261,811; range of 268,816 to 1,298,063). Gemini AI set the window to an integer multiple of both 24 hours and 7 days to align the daily cycle ($f = 1/24\ \mathrm{hr}^{-1}$, bin $k = 28$) and the weekly cycle ($f = 1/168\ \mathrm{hr}^{-1}$, bin $k = 4$) onto the same frequency bins. This was done to keep signal energy from splilling into other bins (spectral leakage). Gemini AI also suggested to subtracte the sample mean so the series oscillates around zero. This sets the zero-frequency component ($\frac{a_0}{2}$, overall average) to zero to prevent it from drowning the daily and weekly patterns we actually want to see.

For Elden Ring (836 raw rows), Gemini AI isolated the 56 monthly peak records from February 2022 through September 2026 (`data/elden_ring_monthly_clean.csv`). The game launched in late February 2022 and thus only captured four days of play (807,951 players), so $t = 0$ was set in March 2022 instead (952,523 players). UTC timestamps were converted into fractional months ($t = \text{days} / 30.4375$) to account for variations in days per month instead of numbering them 0, 1, 2, …, 8 as if every month were the same length. This gave us a 9-month fitting window from March through November 2022 ($t = 0.0000$ to $8.0493$ months) right before the December 2022 "Colosseum" update and Winter Sale, as well as 46 months through September 2026 for out-of-sample testing.


### Limitations

1. The data leaves out PlayStation and Xbox audiences, although this is less impactful for a PC-exlusive title such as Counter-Strike 2.
2. SteamCharts counts players logged in at the same moment, not the total unique players per day or month. The data also mean different things at different timescales: the monthly rows store the monthly peak number of concurrent players, while the recent 30-day window stores hourly snapshots of player count.
3. Free-to-play online games such as Counter-Strike 2 often have bots and farming accounts that lift the overall baseline.
4. The hourly timestamps are recorded globally in UTC, so the 24-hour cycle is a blend of peak gaming hours in Asia, EMEA, and the Americas rather than individual schedules for each region.


## Analyses

Fourier analysis for Counter-Strike 2 and a first-order linear ODE for Elden Ring were used to answer the sub-questions. Other methods mentioned in the course were deemed less than ideal for this project. The reasoning is as follows:
1. The main weakness with Taylor and power series is that they only approximate a function around a single point and lose accuracy the further you move away from it. This does not match the player behavior of Counter-Strike 2 that follows a daily and weekly wave pattern across all full weeks.
2. Second-order linear ODEs are generally used for systems that bounce or overshoot as they settle (e.g., damped oscillation). The limitation of this approach is that Elden Ring's player count drops relatively smoothly in one direction over time toward a floor with no oscillation around it.
3. Coupled systems of ODEs (linear, nonlinear, or chaotic) need a second measurement (e.g., in-game prices or inventory), and chaotic systems fit unpredictable behavior. Counter-Strike 2’s player count cycles clearly follow a periodic pattern, and Elden Ring's player count flattens in a predictable fashion as time increases, so those models don’t fit either case.


### Analysis 1: Fourier Analysis

The python script (`src/analysis_fourier.py`) generated by Gemini AI was ran on the (`data/cs2_hourly_clean.csv`) dataset. The script performs four tasks as follows:
1. It loads the CVS file and subtracts the average player count to remove the constant average ($\frac{a_0}{2}$ at frequency zero) that would drown the daily and weekly patterns as discucsed in the Preprocessing subsection.
2. One major drawback of working with the player counts is that the much more pronounced daily fluctuations obscure the less noticable weekday-to-weekend transition. A low-pass filter is hence used to remove waves that repeat in less than 48 hours (frequencies above $f_c = 1/48\ \mathrm{hr}^{-1}$). The Inverse Fourier Transform to convert these waves back into the player numbers. The result is a curve showing just the weekly trend.
3. A predictability test through data compression is perform that aims to rebuild the four-week curve only from the $K$ strongest waves and the average ($2K + 1$ numbers instead of all 672). If the estimated curve stays within range of the actual hourly data, then we can conclude that player traffic is indeed closely related to daily and weekly cycles and not random spikes.
4. Finally, the script saves the summary numbers (`data/results_fourier.json`) and exports the four-panel figure (`figures/fig1_cs2_fourier_analysis.pdf`).


### Analysis 2: First-Order Linear ODE

For the second analysis, a second Python script (`src/analysis_ode.py`) was run on (`data/elden_ring_monthly_clean.csv`) dataset and can be broken down in five steps:
1. First, the script loads all 56 monthly peaks and splits them into two windows: (1) nine months post-launch (March 2022 ($t = 0$, peak $P_0 = 952{,}523$) through November 2022 ($t = 8.0493$ months)) that shows the natural decline in player count before content expansions or discounts and (2) the other 46 months (December 2022 through September 2026)for out-of-sample testing.
2. After launch, player count dwindles as more players complete the game and move onto the next big releases. This leaves behind a core group of fans ($P_{\mathrm{eq}}$) that continue to stay active. If temporary players leave at a constant decay rate $k$, the population follows a first-order linear (and separable) ODE:

$$
\frac{dP}{dt} = -k(P - P_{\mathrm{eq}}), \qquad P(0) = P_0
$$

Because $f(t, P) = -k(P - P_{\mathrm{eq}})$ and its partial derivative $\frac{\partial f}{\partial P} = -k$ are continuous everywhere, Picard's Theorem guarantees one unique solution for every starting value. Separation of variables or the integrating factor $r(t) = e^{kt}$ produces the exact formula:

$$
P(t) = P_{\mathrm{eq}} + (P_0 - P_{\mathrm{eq}})e^{-kt}
$$

From the decay rate $k$, the script also computes the decay half-life $t_{1/2} = \frac{\ln 2}{k}$ or the time it takes for half of the launch player base above $P_{\mathrm{eq}}$ to fade.

3. After that, the unknown $k$ and $P_{\mathrm{eq}}$ are estimated via nonlinear least-squares curve fitting. When testing the script, Gemini AI pointed out that standard curve fitting tends to overlook more subtle differences at lower user counts. Big launch months, in this case with 952k and 457k players, could distort the curve and leave the smaller ones (36k-47k) ignored. This would result in the curve sitting below the real numbers in months 6-8. This is corrected with a second sensitivity fit on $\ln(P)$ (log-scale) that weights percentage errors equally on both the launch peak and the tail-end of the curve.
4. The chosen starting point ($P_0$) and cutoff/window could potentially influence the estimated decay rate and floor. Hence, two checks are embedded in the script that (1) let $P_0$ float freely and (2) refit the curve on a shorter window to dismiss both as potential drivers.
5. Extrapolating the 2022 curve over the following 46 months is the final step and serves as a test to check whether player counts stay near the esstimated floor ($P_{\mathrm{eq}}$) once external shocks (e.g., DLCs) hit. The summary numbers (`data/results_ode.json`) are saved and the figure (`figures/fig2_elden_ring_ode_decay.pdf`) exported.


## Findings


### Analysis 1

The spectrum shows that the 24-hour cycle alone explains 88.14% of all hourly variation, and adding the 7-day weekly cycle brings the total to 92.67%. In the compression test, keeping just the top $K = 2$ frequencies (5 numbers out of 672, a 99.26% reduction) already reaches $R^2 = 0.9267$ with a root mean squared error (RMSE) of 70,861 players (8.10% average error). Just $K = 4$ frequencies (9 numbers, 98.66% reduction) cross the 95% threshold at $R^2 = 0.9617$ and an RMSE of 51,263 players (5.86% average error), while $K = 10$ reaches $R^2 = 0.9874$ (RMSE 29,405 players, 3.43% average error). Meanwhile, the low-pass filter at $f_c = 1/48\ \mathrm{hr}^{-1}$ cleanly separates the slow weekly wave (6.62% of total variation), which swings smoothly by 238,314 players between mid-week lows (~661k) and weekend highs (~899k), from the daily swings and short-term noise (93.38%).

| Rank | Frequency $f$ ($\mathrm{hr}^{-1}$) | Period | Amplitude (players) | Variance Share | Cumulative | Physical Interpretation |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | $1/24$ | 24.0 h | 347,604 | 88.14% | 88.14% | Global daily gaming cycle |
| 2 | $1/168$ | 168.0 h | 78,863 | 4.54% | 92.67% | 7-day weekend surge |
| 3 | $1/84$ | 84.0 h | 49,820 | 1.81% | 94.49% | 2nd weekly harmonic (sharper Sat–Sun bump) |
| 4 | $1/8$ | 8.0 h | 48,006 | 1.68% | 96.17% | 3rd daily harmonic (Asia/EU/Americas UTC peaks) |
| 5 | $1/6$ | 6.0 h | 41,435 | 1.25% | 97.42% | 4th daily harmonic (asymmetric evening peak) |
| 6 | $1/12$ | 12.0 h | 23,972 | 0.42% | 97.84% | 2nd daily harmonic |


### Analysis 2

Both curves follow the nine-month decline very closely, as shown by $R^2 > 0.994$, and place the half-life roughly at 23 and 26 days. The log-scale fit gives equal weight to percentage errors at both high and low counts, so the MAPE drops in half (from 13.34% to 6.60%) and the player floor $P_{\mathrm{eq}}$ sharpens to $37{,}430 \pm 2{,}124$. The results also show that neither estimate depends on our setup choices: (1)  $P_0$ only shifts by only 0.67% (to 958,893) when set as a free parameter, and (2) the log-scale parameters seldom move even on shorter windows ($k$ stays between $0.924$ and $0.931\ \mathrm{mo}^{-1}$, and $P_{\mathrm{eq}}$ between 37.4k and 38.4k).

Next, we extrapolated the 2022 curve over the next 46 months to see where an autonomous ODE holds up and where outside shocks take over. In the quietest month on record, player counts dipped to close to the 37.4k log-scale floor, at roughly  34,628 players. On the other end of the spectrum, six out of the 46 months broke past 100k, with june 2024 bringing the biggest surge following the "Shadow of the Erdtree" expansion at 780,786 players, though that wave faded fast (431,218 in July, 162,341 in August). Across the 40 calmer months below 100k, the median sat at 56,312 players (interquartile range: 47.7k to 74.5k), as seasonal sales and post-content expansions retention kept player count above the 2022 floor.

| Fit Specification | Decay Rate $k$ ($\mathrm{mo}^{-1}$) | Decay Half-Life $t_{1/2}$ | Loyal Floor $P_{\mathrm{eq}}$ | $R^2$ | RMSE (players) | Avg. % Error (MAPE) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary (Unweighted least squares) | $0.8179 \pm 0.0322$ | 0.847 mo (25.8 days) | $29{,}098 \pm 7{,}667$ | 0.9979 | 13,449 | 13.34% |
| Sensitivity (Log-scale / relative error) | $0.9240 \pm 0.0352$ | 0.750 mo (22.8 days) | $37{,}430 \pm 2{,}124$ | 0.9946 | 21,480 | 6.60% |


### Interpretation

After distilling the raw player count numbers down into some clear metrics (e.g., cycle length, half life,  player floor), there is something concrete for studios to work with. In Counter-Strike 2, a live-service game, over 96% of the hourly variation is due to 4 cycles and the weekend sees an uplift of roughly 238k players compared to the low point in the middle of the week. Based on this data, DevOps engineers can dynamically ramp up or wind down their Cloud service just before or after daily and weekend surges to reduce costs and perform maintenance when the player count is at its lowest.
 
Release-driven games follow a very different calendar. Elden Ring's launch peak cuts in half every 23 to 26 days and settles near a 37,000 players floor within a few months. Operations teams can rent extra cloud capacity for online features during launch month and step it down on a clear schedule instead of paying for unused servers half a year later. From a marketing standpoint, the analysis also shows that interest rarely rebounds on its own. Major jumps only appeared when outside catalysts arrived, whether through a major content expansion (e.g., "Shadow of the Erdtree" DLC) or Steam sales that kept calmer months near a 56,312 median. Product and marketing teams can use this information to properly time discounts and new content drops to extend the game's life cycle. 


## Repository structure

```text
├── README.md                              # Project documentation, methodology, findings, and website URL
├── .gitignore                             # Excludes virtual environments, Python caches, and OS/editor clutter
├── requirements.txt                       # Python dependencies (numpy, matplotlib, requests)
├── data/
│   ├── cs2_raw.csv                        # Frozen raw SteamCharts JSON snapshot for Counter-Strike 2 (951 rows)
│   ├── cs2_hourly_clean.csv               # Uniform 1.0000h UTC grid for Counter-Strike 2 (N = 672, 4 weeks)
│   ├── elden_ring_raw.csv                 # Frozen raw SteamCharts JSON snapshot for Elden Ring (836 rows)
│   ├── elden_ring_monthly_clean.csv       # 56 monthly peak records for Elden Ring with exact fractional months
│   ├── fetch_metadata.json                # Snapshot capture timestamp (2026-12-02 18:15:47 UTC) and diagnostics
│   ├── results_fourier.json               # Saved numerical summary for Analysis 1 (Fourier analysis)
│   └── results_ode.json                   # Saved numerical summary for Analysis 2 (First-order linear ODE)
├── src/
│   ├── fetch_data.py                      # Fetches SteamCharts JSON endpoints and exports raw/cleaned CSVs
│   ├── analysis_fourier.py                # Analysis 1: DFT spectrum, low-pass filter, Top-K compression & Figure 1
│   ├── analysis_ode.py                    # Analysis 2: First-order linear ODE fits, slope field, OOS test & Figure 2
│   ├── export_web_data.py                 # Exports precomputed real data arrays for the interactive web charts
│   └── run_all.py                         # Single-command runner for both analyses (frozen CSVs or --refetch)
├── figures/
│   ├── fig1_cs2_fourier_analysis.pdf      # Exported vector PDF figure for Analysis 1
│   ├── fig1_cs2_fourier_analysis.png      # High-DPI PNG copy of Figure 1
│   ├── fig2_elden_ring_ode_decay.pdf      # Exported vector PDF figure for Analysis 2
│   └── fig2_elden_ring_ode_decay.png      # High-DPI PNG copy of Figure 2
└── docs/
    ├── index.html                         # Interactive project website (GitHub Pages entry point)
    └── assets/
        ├── fig1_cs2_fourier_analysis.pdf  # Downloadable vector PDF copy of Figure 1 for the website
        ├── fig1_cs2_fourier_analysis.png  # Displayed PNG copy of Figure 1 for the website
        ├── fig2_elden_ring_ode_decay.pdf  # Downloadable vector PDF copy of Figure 2 for the website
        ├── fig2_elden_ring_ode_decay.png  # Displayed PNG copy of Figure 2 for the website
        ├── web_data.json                  # Precomputed real time-series JSON used by the web explorers
        └── web_data.js                    # JS data wrapper enabling both local file:// and GitHub Pages loading

```
## Website URL

https://aneselmoqaddam.github.io/AM-project-0566787/

## Replicability

Install the dependencies and run the scripts from the repository root:

```bash
pip install -r requirements.txt
python src/run_all.py             # Reproduces both analyses and figures from the frozen Dec 2 CSVs
python src/export_web_data.py     # Rebuilds the data files used by the interactive website
python src/fetch_data.py          # Optional: extracts fresh live data from SteamCharts into data/
python src/run_all.py --refetch   # Optional: extracts fresh data first, then re-runs both analyses
```
