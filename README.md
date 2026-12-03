# Project: Advanced Mathematics for Business & Technology


## Topic


In a global gaming market reaching \$213.9 billion in 2026 (Newzoo), player traffic sits at the center of many technical and business decisions. For engineering teams, quantifying daily and weekly load cycles helps with setting up cloud server auto-scaling to minimize peak-hour lag and outages while also cutting compute power to reduce costs when player count is low. Likewise, approximating how quickly the post-launch player count drops by half ($t_{1/2} = \frac{\ln 2}{k}$) and the player floor ($P_{\mathrm{eq}}$) tells studios when servers can scale down safely and when engagement has stabilized enough for content expansions (e.g., major patches, DLCs, etc.) or Steam sales to inject life back into the game or franchise and maximize return.

This project aims to investigate how mathematically predictable PC gaming player populations on Steam are across two different timescales: (1) whether Fourier analysis can extract, denoise, and compress the short-term hourly cycles of a live-service game (e.g., Counter-Strike 2), and (2) whether a first-order linear ODE can model the post-launch player decay and player count floor of a game release (e.g., Elden Ring).


## Data sources

All data in this project come from SteamCharts, a website that records live and historical player counts from Valve's official Steam Web API (`ISteamUserStats/GetNumberOfCurrentPlayers`). A python script `src/fetch_data.py` pulls time-series data using HTTP GET requests for [Counter-Strike 2 (AppID 730)](https://steamcharts.com/app/730/chart-data.json) and [Elden Ring (AppID 1245620)](https://steamcharts.com/app/1245620/chart-data.json). Because SteamCharts' recent 30-day hourly window moves forward constantly, the script saves CSV snapshots in `data/`. The snapshots used for this projects were captured on December 2, 2026 at 18:15:47 UTC and passed integrity checks with no missing values, duplicate timestamps, negative counts, and with increasing UTC timestamps.


### Preprocessing

SteamCharts files mix three sampling intervals in one array: monthly history (at least 600 hours apart), a daily bridge (around 24 hours), and an hourly tail (roughly 1 hours). For Counter-Strike 2 (951 raw rows), I kept the last 720 hours (i.e., 30 days), looked at the hourly section and ran it through an AI to check for any discrepenties. Gemini AI spotted irregular polling in the data, with gaps ranging from 0.9631 to 1.0369 hours, and because a Discrete Fourier Transform assumes uniform timestamps, the series was first linearly interpolated onto a more suitable series with 1.0000-hour UTC invtervals. Then, The series was trimmed to $N = 672$ hours, which corresponds to four full weeks from November 4 at 18:00 UTC to December 2 at 17:00 UTC (`data/cs2_hourly_clean.csv`, 758,078 average concurrent players; standard deviation of 261,811; range of 268,816 to 1,298,063). The window was set to an integer multiple of both 24 hours and 7 days to align the daily cycle ($f = 1/24\ \mathrm{hr}^{-1}$, bin $k = 28$) and the weekly cycle ($f = 1/168\ \mathrm{hr}^{-1}$, bin $k = 4$) onto the same frequency bins. This was done to keep signal energy from smearing into neighboring bins (spectral leakage). Gemini AI also suggested to subtracte the sample mean so the series oscillates around zero. This sets the zero-frequency component ($\frac{a_0}{2}$, overall average) to zero to prevent it from drowning the daily and weekly patterns we actually want to see.


For Elden Ring (836 raw rows), Gemini AI isolated the 56 monthly peak records from February 2022 through September 2026 (`data/elden_ring_monthly_clean.csv`). The game launched in late February 2022 and thus only captured four days of play (807,951 players), so $t = 0$ was set in March 2022 instead (952,523 players). Since calendar months vary from 28 to 31 days, UTC timestamps were converted into fractional months ($t = \text{days} / 30.4375$) instead of simply numbering them 0, 1, 2, …, 8 as if every month were the same length. This gave us a nine-month fitting window from March through November 2022 ($t = 0.0000$ to $8.0493$ months) right before the December 2022 "Colosseu" update and Winter Sale, as well as 46 months through September 2026 for out-of-sample testing.


### Limitations


1. The data leave out PlayStation and Xbox audiences, although less impactful for a PC-exlusive title such as Counter-Strike 2.
2. SteamCharts counts players logged in at the same moment, not the total unique players per day or month. The data also mean different things at different scales: the monthly rows store the monthly peak number of concurrent players, while the recent 30-day window stores hourly snapshots of player count.
3. Free-to-play online games such as Counter-Strike 2 often have bots and farming accounts that lift the overall baseline.
4. The hourly timestamps are recorded globally in UTC, so the 24-hour wave is a blend of peak gaming hours in Asia, EMEA, and the Americas rather than individual schedules for each region.


## Analyses

LSGs: Fourier
SPGs: First-order ODE

## Findings


## Limitations


## Repository structure


## Website URL


