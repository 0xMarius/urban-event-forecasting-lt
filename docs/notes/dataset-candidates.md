I'll summarize [headers.json](cci:7://file:///c:/Users/Marius/dev/spinta-scraper/headers.json:0:0-0:0) with a read-only script to find tables that have both time and location columns, since those are what event forecasting needs.

The output got cut off, so I'll print just the matching table paths.

The start of the list was cut off too, so I'll search directly for event-type tables (incidents, violations, traffic, fires, police, IRD) and print their headers.

The first lines (probably the `ird` police data) were cut off, so I'll print just those.

[headers.json](cci:7://file:///c:/Users/Marius/dev/spinta-scraper/headers.json:0:0-0:0) only has column names. I haven't checked row counts, date ranges, or data quality, and the crawl may not have covered every dataset. With that caveat, these tables have both a **time** and a **location** column and record **events**, which is what event forecasting needs. All paths are under `https://get.data.gov.lt/datasets/gov/`.

# Best candidates
tiesiog paiimam ir isbandom visus angle, ieskom kur buvo pagalbos skambuciai kazkokiais svarbiais eventais, pavydziui oro pazeidimas ar kazkoks kur buvo tose koordinatese.

- **`bpc/pagalbos_skambuciai/*` (112 emergency calls):**
  - `IvykiuKoordinates`: `ivykio_id, metai, menuo, ivykio_tipo_kodas, koordinate`
  - `IvykiuLaikas`: `menuo, savaites_diena, valanda, minute, ivykiu_skaicius`
  - `IvykiuSavivaldybes`: `savivaldybe, metai, menuo, ivykiu_skaicius`
  - `IvykiuKlasifikatorius`: the event type lookup table
  - This is already the dataset in your `term_paper/data`. It gives counts per region per month, which suits LSTM, TCN or spatio-temporal graph models (STGNN).
- **`ird/anr/Str45Pazeidimas` (police offence records):** `anr_uzregistruota, savivaldybe, vietos_objektas_lygis_1_lt/2_lt, koordinate, ank_straipsnis`. Point events with coordinates, good for hotspot or grid forecasting.
- **`ird/anr/KetPazeidejas`:** offences with date, age, sex and article, but **no location**. It's the one your term paper currently loads, and it's only usable for time series.
- **`ird/anr/Nusizengimas`:** offence counts by `month` and article, already aggregated.
- **`vilniaus_m_sav/registruotos_problemos/Problema` (Vilnius citizen problem reports):** `problemos_tipas, problem_reg_data, problem_issprend_data, ilguma_wgs, platuma_wgs`. Useful for both how many reports come in and how long they take to resolve.
- **`vilniaus_m_sav/nusizengimai/Pazeidimas` (Vilnius violations, e.g. parking):** `laikas, geometrija_adp, pazeidimas, ar_nutempta`.
- **`siauliu_sviesa/administraciniai_nusizengimai_leidimai/Pazeidimas` (Šiauliai parking violations):** `pazeidimo_data, vda_pazeidimo_vietos_koordinates, parkavimo_zona`.
- **`via_lietuva/eismo_ribojimai/Kliutis`, `Renginys`, `Remontas` (road obstacles, events, repairs):** start and end timestamps, geometry, `poveikis_eismui`.
- **`nvsc/uzkreciamos_ligos/atvejai/Bendrieji`, `GyvenamojiVieta` (infectious disease cases):** report date, `miestas` or `susirgimo_menuo`.
- **`ltsa/gelezinkeliu_eismo_ivykiai/RailwayIncident` (railway incidents):** incident type, station, casualties. Lower volume.

# Extra inputs (context, not the events themselves)

- **Weather:** `lhmt/stebejimai/Matavimas` has hourly `stebejimo_laikas, oro_temp, vejo_greitis, ...` plus station coordinates. It's a strong input for most urban event models.
- **Air quality:** `aaa/oro_stociu_matavimai/Averages` together with `Station`.
- **Mobility:** `viesasis_transport/gps_duomenys/*ViesasisTransportas` (public transport GPS, per city) and `sp/keleiviu_srautai/Stotele` (passenger counts per stop and time). These can stand in for crowd density.
- **Planned events:** `via_lietuva/eismo_ribojimai/Renginys` and `lrsk/seimo_renginiai/Ivykis`.
- **Static area features:** `rc/gr/amzius_lytis_pilietybe` (population by municipality), `rc/ntr/ntr_pastatai` (buildings), `ltsa/viesasis_transportas/Stop` (public transport stops).

# Suggested setup

1. **Target:** Use `bpc/.../IvykiuSavivaldybes` (municipality × month) or `IvykiuKoordinates` binned into a grid. Or use `ird/anr/Str45Pazeidimas` for offence counts.
2. **Inputs:** Add weather from `lhmt/.../Matavimas` aggregated to the same time step, calendar features (you already have weekday and hour in `IvykiuLaikas`), and population.
3. **Model:** LSTM or TCN per region, or a spatio-temporal graph model with municipalities as nodes. Compare against the naive baseline you already have.

I can pull row counts and date ranges for these tables next, so you can check how much history each one has.

str45pazeidimas + uzkreciamos ligos atvejai (spatio temporal, month), bet netinka nes ten daugiausia tiesiog covid atvejai
ketpazeidimas + oras (geospatial)
uzkreciamos ligos atvejai + oras (geospatial)
