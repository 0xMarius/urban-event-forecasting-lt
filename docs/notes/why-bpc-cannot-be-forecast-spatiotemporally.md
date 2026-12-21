No, there's no per-event ID shared between the two tables — I checked this directly:

- `IvykiuKoordinates.ivykio_id` (e.g. `0000010c234e`) is a unique per-event identifier — all ~1.97M rows have distinct values. This is the real "event ID."
- `IvykiuLaikas` has **no `ivykio_id` column at all**. Its `_id` column (e.g. `000009fd-0b2b-...`) is just the dataset's own row/record UUID (a Spinta API artifact), not a foreign key to individual events — I confirmed zero overlap between `IvykiuLaikas._id` and `IvykiuKoordinates.ivykio_id`.

The only columns the two tables actually share are `ivykio_tipo_kodas._id` (event **type**) and `menuo` (month) — which is exactly what `main.py` already joins on:

```python
BPC_coords.join(BPC_classes, ...).join(BPC_times, on=["ivykio_tipo_kodas._id", "menuo"])
```

But this join is many-to-many, not one-to-one:

| Table | rows per (event-type, month) |
|---|---|
| `IvykiuKoordinates` | up to ~87,000 (one row per individual call) |
| `IvykiuLaikas` | up to 1,008 (one row per weekday × hour × minute-bucket breakdown) |

So joining them doesn't attach a real time-of-day to a real coordinate — it produces a cartesian product within each type+month group (every coordinate gets duplicated across all ~1,008 weekday/hour buckets, and vice versa). That's why `BPC_events.shape[0]` in your `main.py` output balloons way past the original ~2M coordinate rows — it's a statistical artifact, not a true per-event association.

**Bottom line:** you cannot recover "this specific call happened at this specific coordinate AND at this specific hour" from this dataset — that granularity was lost when BPC published `IvykiuLaikas` as an aggregated (type × month × weekday × hour × minute) count table rather than per-event timestamps. The best you can honestly do is treat the two tables separately (spatial distribution per type/month from `IvykiuKoordinates`; temporal-of-day seasonality profile per type from `IvykiuLaikas`) and use the latter only as a seasonal feature/prior, not as a true join.