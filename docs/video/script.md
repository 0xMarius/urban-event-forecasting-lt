# Narration script

Generated from voice/cues_*.json by script.py. Edit the chapter files, not this file.

## Intro (21 s)

- `0:00.1` Can a more complex model forecast public events in Lithuania better than a simple rule?
- `0:06.3` This term paper compares eleven trained models with naive baselines on four open government datasets.
- `0:14.0` The short answer: it depends on the data, and the simplest rule is hard to beat.

## P1 (94 s)

- `0:00.1` Part 1. Four open datasets.
- `0:03.6` All four datasets come from Lithuania's open data portal, get.data.gov.lt.
- `0:10.6` NVSC counts infectious-disease cases per municipality, diagnosis and month: 199 months in the panel. Height shows all cases since the start.
- `0:22.1` Most cases are reported in the big cities, so the counts differ a lot between municipalities.
- `0:28.2` BPC counts 112 emergency calls per municipality and event type, but only 17 usable months.
- `0:36.3` With so short a history, BPC is the most uncertain of the four panels.
- `0:42.3` KET counts traffic-offence citations per legal article. They grew about four-fold in six years.
- `0:49.3` A strong trend like this is hard for some models, as part 6 will show.
- `0:55.1` NOTAM records which military airspace zones are active on each day. Red zones are active.
- `1:01.6` There are 41 zones; the circles come from the published notices, and 9 zones without a circle are not drawn.
- `1:09.0` This panel is daily, and the question is yes or no: will the zone be active?
- `1:14.7` Cleaning had to handle a reporting outage, partly downloaded months, invalid values and the real COVID-19 drop.
- `1:23.5` So: four datasets, six panels from 2,232 rows to over 1 million, and one shared forecasting protocol.

## P2 (68 s)

- `0:00.1` Part 2. How the forecasts were tested.
- `0:03.7` Each dataset becomes a panel: one value per series and period.
- `0:08.1` One series is one row through time: here, one diagnosis in one municipality.
- `0:14.7` Every feature is computed from earlier periods only: lags, rolling means and the calendar month.
- `0:21.2` The blue window is what the model may see; the yellow point is what it must predict.
- `0:26.6` The latest twenty percent of periods are the test set, forecast one step at a time.
- `0:31.9` Two naive rules set the bar: persistence repeats the last value, the series mean repeats the average.
- `0:39.1` A trained model, here XGBoost in green, has to beat both rules to be worth its complexity.
- `0:46.2` Errors are measured as RMSLE, the RMSE of log1p counts, so small and large series count alike. Lower is better.
- `0:56.0` For NOTAM, which is yes or no, the metric is ROC AUC, where higher is better.
- `1:02.0` Each model was trained with five random seeds, so run-to-run variation is visible.

## P3 (55 s)

- `0:00.1` Part 3. Three kinds of models.
- `0:03.5` Gradient-boosted trees, XGBoost and CatBoost, add up many small decision trees.
- `0:09.5` Their forecast is a step function. Beyond the training range it stays flat at the edge.
- `0:16.0` Neural networks trained from scratch: two MLPs, TabNet, FT-Transformer, TabM and MLP-PLR.
- `0:24.7` They learn everything from the panel itself, and with their default settings.
- `0:29.8` TabPFN is different: it was pretrained on synthetic tables and learns the new data from the rows it is given as context.
- `0:40.8` The local versions could hold only part of the longest panel; TabPFN-4 ran on its provider's servers with the full history.
- `0:49.7` All models got the same lag and calendar features, so the comparison is fair.

## P4 (76 s)

- `0:00.1` Part 4. Results.
- `0:03.5` On the long disease panel, XGBoost wins: RMSLE 0.324, 11.1% better than persistence.
- `0:14.6` On the daily airspace panel too: ROC AUC 0.944 against 0.845 for yesterday's value.
- `0:25.4` The trending traffic panel is harder. Persistence scores 0.485, and nine of eleven trained models are worse.
- `0:34.5` Only the pretrained TabPFN-4 and TabPFN-3.5 beat it, in every run: best 0.461.
- `0:44.6` On the short 112 panel, TabPFN-3.5 is 11% better than the series mean. With only three test months, treat that as exploratory.
- `0:57.0` Across all six panels, no method wins everywhere: trees lead on the long panels, the foundation models on the short ones.
- `1:05.1` Not in the chart: a single TabPFN-4 run with the full disease history came second, 8.9% better than persistence.

## P5 (27 s)

- `0:00.1` Part 5. Further ahead.
- `0:03.5` Further ahead, learned models gain more over persistence: on NVSC from 11% one month ahead to 19% six months ahead.
- `0:13.7` TabPFN-4 was not run at twelve months, so its line stops at six.
- `0:19.6` The exception: three months ahead on KET, persistence beat every model.

## P6 (62 s)

- `0:00.1` Part 6. Why neural networks failed.
- `0:03.7` Three failure modes explain most of the misses.
- `0:07.0` First, extrapolation. On a trending panel, two of fourteen test months lie above anything seen in training.
- `0:14.7` Trees stay at the edge of the training range, but a neural network with a linear output can shoot far past it.
- `0:22.4` Second, instability. Over five seeds, TabNet's error on BPC leaf ranged from 0.640 to 1.145; no other model varied by more than 0.067.
- `0:38.3` Third, limited context. TabPFN-2.5 saw only the last 8 of 150 disease months and fell behind persistence.
- `0:49.0` With the full history, a single TabPFN-4 run reached 0.332, against 0.412 to 0.415 for the local versions.

## P7 (35 s)

- `0:00.1` Part 7. Weather.
- `0:03.5` Adding monthly weather changed little on NVSC, gave mixed results on KET and harmed most models on the short 112 panel.
- `0:15.2` Weather and disease counts look related, 139 of 1,128 correlations are significant, but once the season is removed, none are.
- `0:27.0` So most of the apparent weather effect is shared seasonality. Note that the weather experiment is a single run.

## Outro (42 s)

- `0:00.1` To finish, four recommendations.
- `0:02.7` On long panels, use gradient-boosted trees such as XGBoost, and always compare with persistence and the series mean.
- `0:10.7` On short panels, also try a pretrained foundation model such as TabPFN, and give it the whole history.
- `0:18.1` Use neural networks trained from scratch only on long panels without a strong trend, and report several seeds.
- `0:25.5` Treat weather and other outside data as hypotheses, and test them after removing the season.
