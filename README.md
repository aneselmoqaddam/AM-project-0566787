# Project: Advanced Mathematics for Business & Technology


## Topic


In a global gaming market reaching \$213.9 billion in 2026 (Newzoo), player traffic sits at the center of many technical and business decisions. For engineering teams, quantifying daily and weekly load cycles helps with setting up cloud server auto-scaling to minimize peak-hour lag and outages while also cutting compute power to reduce costs when player count is low. Likewise, approximating how quickly the launch player count drops and the player floor tells studios when servers can scale down and when engagement has stabilized enough for timing content expansions (e.g., major patches, DLCs, etc.) or Steam sales to inject life back into the game or franchise and maximize return.

This project aims to investigate how mathematically predictable gaming player populations on Steam are across two different timescales: (1) whether Fourier analysis can extract and denoise the short-term hourly cycles of a live-service game (e.g., Counter-Strike 2), and (2) whether a first-order linear ODE can model the post-launch player decay and player count floor of a game release (e.g., Elden Ring).


## Data sources

All data in this project come from SteamCharts, a website that records live and historical player counts from Valve's official Steam Web API (`ISteamUserStats/GetNumberOfCurrentPlayers`). A python script `src/fetch_data.py` pulls time-series data using HTTP GET requests for [Counter-Strike 2 (AppID 730)](https://steamcharts.com/app/730/chart-data.json) and [Elden Ring (AppID 1245620)](https://steamcharts.com/app/1245620/chart-data.json). SteamCharts' 30-day hourly window moves forward constantly, so to ensure replicability of this project, the script saves CSV snapshots in `data/`. The snapshots used for this projects were recorded on December 2, 2026 at 18:15:47 UTC and passed integrity checks with no missing values, duplicate timestamps, negative counts, and with increasing UTC timestamps.


### Preprocessing

SteamCharts files mix three sampling intervals in one array: monthly history (at least 600 hours apart), a daily bridge (around 24 hours), and an hourly tail (roughly 1 hours). For Counter-Strike 2 (951 raw rows), I kept the last 720 hours (i.e., 30 days), looked at the hourly section and ran it through an AI to check for any discrepenties. Gemini AI spotted irregular polling in the data, with gaps ranging from 0.9631 to 1.0369 hours, and because a Discrete Fourier Transform assumes uniform timestamps, the series was first linearly interpolated onto a more suitable series with 1.0000-hour UTC invtervals. Then, The series was trimmed to $N = 672$ hours, which corresponds to four full weeks from November 4 at 18:00 UTC to December 2 at 17:00 UTC (`data/cs2_hourly_clean.csv`, 758,078 average concurrent players; standard deviation of 261,811; range of 268,816 to 1,298,063). Gemini AI set the window to an integer multiple of both 24 hours and 7 days to align the daily cycle ($f = 1/24\ \mathrm{hr}^{-1}$, bin $k = 28$) and the weekly cycle ($f = 1/168\ \mathrm{hr}^{-1}$, bin $k = 4$) onto the same frequency bins. This was done to keep signal energy from splilling into other bins (spectral leakage). Gemini AI also suggested to subtracte the sample mean so the series oscillates around zero. This sets the zero-frequency component ($\frac{a_0}{2}$, overall average) to zero to prevent it from drowning the daily and weekly patterns we actually want to see.


For Elden Ring (836 raw rows), Gemini AI isolated the 56 monthly peak records from February 2022 through September 2026 (`data/elden_ring_monthly_clean.csv`). The game launched in late February 2022 and thus only captured four days of play (807,951 players), so $t = 0$ was set in March 2022 instead (952,523 players). Since calendar months vary from 28 to 31 days, UTC timestamps were converted into fractional months ($t = \text{days} / 30.4375$) instead of simply numbering them 0, 1, 2, …, 8 as if every month were the same length. This gave us a nine-month fitting window from March through November 2022 ($t = 0.0000$ to $8.0493$ months) right before the December 2022 "Colosseum" update and Winter Sale, as well as 46 months through September 2026 for out-of-sample testing.


### Limitations


1. The data leave out PlayStation and Xbox audiences, although less impactful for a PC-exlusive title such as Counter-Strike 2.
2. SteamCharts counts players logged in at the same moment, not the total unique players per day or month. The data also mean different things at different scales: the monthly rows store the monthly peak number of concurrent players, while the recent 30-day window stores hourly snapshots of player count.
3. Free-to-play online games such as Counter-Strike 2 often have bots and farming accounts that lift the overall baseline.
4. The hourly timestamps are recorded globally in UTC, so the 24-hour wave is a blend of peak gaming hours in Asia, EMEA, and the Americas rather than individual schedules for each region.


## Analyses


### Choice of Methods


Fourier analysis for Counter-Strike 2 and a first-order linear ODE for Elden Ring were used to answer the sub-questions. Other methods mentioned in the course were deemed less than ideal for this project. The reasoning is as follows:

1. The main weakness with Taylor and power series is that they only approximate a function around a single point and lose accuracy the further you move away from it. This does not match the player behavior of Counter-Strike 2 that follows a daily and weekly wave pattern across all full weeks.
2. Second-order linear ODEs are generally used for systems that bounce or overshoot as they settle (e.g., damped oscillation). The limitation of this approach is that Elden Ring's player count drops relatively smoothly in one direction over time toward a floor with no oscillation around it.
3. Coupled systems of ODEs (linear, nonlinear, or chaotic) need a second measurement (e.g., in-game prices or inventory), and chaotic systems fit unpredictable behavior. Counter-Strike 2’s player count cycles clearly follow a periodic pattern, and Elden Ring's player count flattens in a predictable fashion as time increases, so those models don’t fit either case.


### Analysis 1: Fourier Analysis


The python script (`src/analysis_fourier.py`) generated by Gemini AI was ran on the (`data/cs2_hourly_clean.csv`) dataset. The script performs four tasks as follows:
1. Player counts jump up and down sharply every day, and those loud daily swings drown out the smaller, slower rise and fall between weekdays and weekends. A low-pass filter fixes this by dropping fast waves that repeat in less than 48 hours (frequencies above $f_c = 1/48\ \mathrm{hr}^{-1}$) and keeping only slower waves.
2. One major drawback of working with the player counts is that the much more pronounced daily fluctuations obscure the less noticable weekday-to-weekend transition. A low-pass filter is hence used to remove waves that repeat in less than 48 hours (frequencies above $f_c = 1/48\ \mathrm{hr}^{-1}$). The Inverse Fourier Transform to convert these waves back into the player numbers. The result is a curve showing just the weekly trend.
3. A predictability test through data compression is perform that aims to rebuild the four-week curve only from the $K$ strongest waves and the average ($2K + 1$ numbers instead of all 672). If the estimated curve stays within range of the actual hourly data, then we can conclude that player traffic is indeed closely related to daily and weekly cycles and not random spikes.
4. Finally, the script saves the summary numbers (`data/results_fourier.json`) and exports the four-panel figure (`figures/fig1_cs2_fourier_analysis.pdf`).

| Rank | Frequency $f$ ($\mathrm{hr}^{-1}$) | Period | Amplitude (players) | Variance Share | Cumulative | Physical Interpretation |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | $1/24$ | 24.0 h | 347,604 | 88.14% | 88.14% | Global daily gaming cycle |
| 2 | $1/168$ | 168.0 h | 78,863 | 4.54% | 92.67% | 7-day weekend surge |
| 3 | $1/84$ | 84.0 h | 49,820 | 1.81% | 94.49% | 2nd weekly harmonic (sharper Sat–Sun bump) |
| 4 | $1/8$ | 8.0 h | 48,006 | 1.68% | 96.17% | 3rd daily harmonic (Asia/EU/Americas UTC peaks) |
| 5 | $1/6$ | 6.0 h | 41,435 | 1.25% | 97.42% | 4th daily harmonic (asymmetric evening peak) |
| 6 | $1/12$ | 12.0 h | 23,972 | 0.42% | 97.84% | 2nd daily harmonic |

The spectrum shows that the 24-hour cycle alone explains 88.14% of all hourly variation, and adding the 7-day weekly cycle brings the total to 92.67%. In the compression test, keeping just the top $K = 2$ frequencies (5 numbers out of 672, a 99.26% reduction) already reaches $R^2 = 0.9267$ with a root mean squared error (RMSE) of 70,861 players (8.10% average error). Just $K = 4$ frequencies (9 numbers, 98.66% reduction) cross the 95% threshold at $R^2 = 0.9617$ and an RMSE of 51,263 players (5.86% average error), while $K = 10$ reaches $R^2 = 0.9874$ (RMSE 29,405 players, 3.43% average error). Meanwhile, the low-pass filter at $f_c = 1/48\ \mathrm{hr}^{-1}$ cleanly separates the slow weekly wave (6.62% of total variation), which swings smoothly by 238,314 players between mid-week lows (~661k) and weekend highs (~899k), from the daily swings and short-term noise (93.38%).


### Analysis 2: First-Order Linear ODE





## Findings


l


## Repository structure


## Website URL


