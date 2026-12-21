"""NOTAM/holiday features for zone activation: D) schedule parsing, zone-name matching,
holiday dates, and that NOTAM coverage only uses NOTAMs published (and not yet replaced)
by the forecast origin."""

import unittest
from datetime import date, timedelta

import polars as pl

from src import notam_exog_forecast as ne

RAW = ("DAN014 190838GG EYVNYNYL190837 EUECYIYN(A4093/26 NOTAMNQ) EYVL/QRDCA/IV/BO /W /000/067/5535N02112E004"
       "A) EYVL B) 2606200600 C) 2606222100D) 20 0600-2300, 22 0600-2100E) DANGER AREA EYD16 KLAIPEDA ACTIVATED"
       "F) GND G) 6650FT AMSL)")


class ScheduleTests(unittest.TestCase):
    def test_no_schedule_or_times_only_is_every_day(self):
        s, e = date(2026, 6, 20), date(2026, 6, 22)
        self.assertEqual(len(ne.schedule_days(None, s, e)), 3)
        self.assertEqual(len(ne.schedule_days("0600-1400 1500-1800", s, e)), 3)
        self.assertEqual(len(ne.schedule_days("DAILY 0600-1400", s, e)), 3)

    def test_day_lists_ranges_and_months(self):
        s, e = date(2026, 6, 20), date(2026, 6, 24)
        self.assertEqual(ne.schedule_days("20 0600-2300, 22-23 0600-1600", s, e),
                         [date(2026, 6, 20), date(2026, 6, 22), date(2026, 6, 23)])
        s, e = date(2025, 11, 30), date(2025, 12, 2)
        self.assertEqual(ne.schedule_days("NOV 30 0600-1500, DEC 02 0600-1500", s, e),
                         [date(2025, 11, 30), date(2025, 12, 2)])

    def test_weekdays(self):
        s = date(2026, 6, 15)  # Monday
        days = ne.schedule_days("MON-WED 0600-1400", s, s + timedelta(days=6))
        self.assertEqual([d.weekday() for d in days], [0, 1, 2])


class ZoneKeyTests(unittest.TestCase):
    def test_booking_names_match_notam_designators(self):
        self.assertEqual(ne.zone_key("EYD9 Pabradė"), "EYD9")
        self.assertEqual(ne.zone_key("TESA 310A"), "EYTESA310A")
        self.assertEqual(ne.zone_key("EYTSA6 Pociūnai"), "EYTSA6")
        self.assertEqual(ne.zone_keys("TEMPORARY SEGREGATED AREA TSA2A (EYTSA2A) ACTIVATED"), {"EYTSA2A"})
        self.assertEqual(ne.zone_keys("EYD10 RUKLA AND EYD11 ROKAI"), {"EYD10", "EYD11"})


class ParseTests(unittest.TestCase):
    def test_parse_notam(self):
        n = ne.parse_notam(RAW, date(2026, 6, 19))
        self.assertEqual(n["id"], "A4093/26")
        self.assertIsNone(n["replaces"])
        self.assertEqual(n["zones"], {"EYD16"})
        self.assertEqual(n["days"], [date(2026, 6, 20), date(2026, 6, 22)])

    def test_replacement_is_recorded(self):
        raw = RAW.replace("(A4093/26 NOTAMN", "(A4100/26 NOTAMR A4093/26")
        self.assertEqual(ne.parse_notam(raw, date(2026, 6, 19))["replaces"], "A4093/26")


class HolidayTests(unittest.TestCase):
    def test_easter_and_fixed_days(self):
        self.assertEqual(ne.easter(2025), date(2025, 4, 20))
        self.assertEqual(ne.easter(2026), date(2026, 4, 5))
        hol = ne.lithuanian_holidays([2025])
        for d in [date(2025, 2, 16), date(2025, 4, 21), date(2025, 7, 6), date(2025, 12, 24)]:
            self.assertIn(d, hol)
        self.assertNotIn(date(2025, 4, 22), hol)


class CoverageCausalityTests(unittest.TestCase):
    def _panel(self):
        return pl.DataFrame({"zone_name": ["EYD16 Klaipėda"], "rezervation_date": [date(2026, 6, 20)]})

    def _coverage(self, issued, withdrawn=None):
        notams = [{"id": "A1/26", "replaces": None, "issued": issued, "zones": {"EYD16"}, "days": [date(2026, 6, 20)]}]
        if withdrawn:
            notams.append({"id": "A2/26", "replaces": "A1/26", "issued": withdrawn, "zones": {"EYD16"}, "days": []})
        return ne.notam_coverage(notams)

    def _cover(self, coverage, horizon, extra_lag=0):
        return ne.add_notam_features(self._panel(), coverage, horizon, extra_lag)["notam_cover"].item()

    def test_only_notams_published_by_the_origin(self):
        cov = self._coverage(issued=date(2026, 6, 17))  # 3 days before the target day
        self.assertEqual(self._cover(cov, horizon=1), 1)
        self.assertEqual(self._cover(cov, horizon=3), 1)
        self.assertEqual(self._cover(cov, horizon=4), 0)
        self.assertEqual(self._cover(cov, horizon=3, extra_lag=1), 0)

    def test_replaced_notam_stops_counting(self):
        cov = self._coverage(issued=date(2026, 6, 10), withdrawn=date(2026, 6, 18))
        self.assertEqual(self._cover(cov, horizon=3), 1)   # origin 06-17: replacement not yet issued
        self.assertEqual(self._cover(cov, horizon=2), 0)   # origin 06-18: replaced, and A2 covers nothing


if __name__ == "__main__":
    unittest.main()
