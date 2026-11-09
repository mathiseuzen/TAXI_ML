# 13 — Fleet size by hour and year

Status: used by the cross-validation of note 12 (run of 2026-11-09).

## Why

Until the first run of note 12, the fleet was a constant number of taxis (1.5 times the peak number of occupied taxis, about 3,500). That number was an assumption. It also ignored two facts: the real fleet grows from year to year, and it changes during the day. The TLC publishes a monthly report with the number of yellow taxis on the road, so the fleet can now follow the data.

## Source

`data/raw/tlc_monthly_report.csv`, downloaded by `scripts/download_data.py` from the TLC page "Aggregated Reports" (`data_reports_monthly.csv`). The file is fetched again at each run, because the TLC updates it every month. Rows used: `License Class = Yellow`. Columns used: `Vehicles Per Day`, `Avg Hours Per Day Per Vehicle`, `Avg Minutes Per Trip`, `Trips Per Day`.

## How the fleet is built (`fleet_profile` in `scripts/fleet.py`)

1. **Average level.** Taxis on the road at one time = vehicles per day × hours per day per vehicle ÷ 24, taken for each month and averaged over the months of the years of the period. Result: about 2,230 (2022), 2,430 (2023), 2,700 (2024), 3,130 (2025), 3,000 (2026, January to July).
2. **Shape over the week.** The report has no hourly figures, so the number of taxis on duty at each weekday and hour is taken proportional to the number of taxis carrying a client then (clients per hour × mean trip time). The profile is scaled so that its mean over the week is the level of step 1. **This is an assumption.**
3. **Going on and off duty.** At each 5-minute step the simulator compares the number of taxis on duty with the profile. If there are too many, idle taxis leave. If there are too few, new taxis start in a zone drawn from the pickups of that hour. Rates (empty share, income per hour) are per taxi-hour on duty.
4. **In the cross-validation.** The policy learns with the profile of its training years and is run with the profile of the held-out year. For example the policy of the 2024 fold learns with 2,331 taxis on average (2022 and 2023) and is run with 2,699 (2024). In the final test it learns with 2,454 and is run with 3,081.

## What the report also says

Occupancy, computed as trips per day × minutes per trip ÷ (vehicles per day × hours per vehicle): 53 % in 2022, 49 % in 2023, 47 % in 2024, 48 % in 2025, 47 % in 2026. So about half of the on-duty time is empty in reality. With the real fleet, the empty share of the simulator for B2 (stay put) is 0.71 to 0.77, closer to this than the 0.84 to 0.95 obtained with the constant fleet of 3,500.

## Limits

1. **The shape is an assumption** and has big effects: it gives about 100 to 350 taxis at 3-4 h and 4,200 to 5,900 at rush hour. Real night fleets are probably less small. Another shape, for example a mix of the occupied-taxi shape and a flat one, was not tried.
2. **"Vehicles on the road" is the TLC definition** (vehicles with at least one trip in the day). Hours per vehicle are those of the report, not of a shift schedule.
3. **A taxi that goes off duty disappears** at the end of its idle period. Real drivers end shifts at fixed times and in certain places.
4. **The fleet of the held-out year differs from the one the policy learned with** (up to 25 % more taxis in the test). This mimics reality, but it also mixes two effects: the generalisation to a new year and the change of fleet size.
5. Yellow taxis only. The demand of other services is not in the data, so it does not take part in the fleet either.
