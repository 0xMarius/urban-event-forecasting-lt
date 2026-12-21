from base import *
import facts as fx

F = S.F
SHORT = {"Vilnius city municipality": "Vilnius", "Kauno miesto savivaldybė": "Kaunas", "Klaipėda City Municipality": "Klaipėda",
         "Šiaulių miesto savivaldybė": "Šiauliai", "Panevėžio miesto savivaldybė": "Panevėžys"}
DATASETS = [("BPC", "112 emergency calls", "municipality × event type × month", BLUE),
            ("KET", "Traffic offences", "legal article × month", YEL),
            ("NVSC", "Infectious diseases", "municipality × diagnosis × month", GREEN),
            ("NOTAM", "Airspace restrictions", "zone × day", RED)]


def cards(scale=1.0):
    g = VGroup()
    for i, (code, what, shape, col) in enumerate(DATASETS):
        r = RoundedRectangle(width=2.9, height=2.2, corner_radius=0.15, stroke_color=col, stroke_width=3, fill_color=col, fill_opacity=0.08)
        g.add(VGroup(r, txt(code, 40, col, True).move_to(r.get_center() + UP * 0.55), para(what, 16, 24, align=ORIGIN).move_to(r.get_center() + DOWN * 0.05),
                     para(shape, 20, 18, GREY, align=ORIGIN).move_to(r.get_center() + DOWN * 0.68)).shift(RIGHT * (i - 1.5) * 3.15))
    return g.scale(scale)


class Intro(Voiced):
    def construct(self):
        title = VGroup(txt("Forecasting urban events", 60, WHITE, True), txt("in Lithuania's regions", 60, WHITE, True)).arrange(DOWN, buff=0.25).move_to([0, 1.6, 0])
        sub = txt("Term paper · Marius Marmakas · Vytautas Magnus University", 26, GREY).move_to([0, 0.2, 0])
        n_models = len(fx.ORIGINAL | fx.NEWER)
        q = "Can a more complex model forecast public events in Lithuania better than a simple rule?"
        self.speak(q)
        self.play(FadeIn(title, shift=UP * 0.2), FadeIn(sub), run_time=1.0)
        self.hold(2.0)
        qq = para(q, 48, 32, YEL, align=ORIGIN).move_to([0, -1.6, 0])
        self.play(FadeIn(qq), run_time=0.6)
        self.wait_voice(0.3)
        c = cards(0.95).move_to([0, -0.6, 0])
        s2 = f"This term paper compares {fx.words(n_models)} trained models with naive baselines on four open government datasets."
        self.speak(s2)
        self.play(FadeOut(qq), FadeOut(sub), title.animate.scale(0.7).move_to([0, 2.7, 0]), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(x, shift=UP * 0.2) for x in c], lag_ratio=0.3, run_time=2.2))
        self.wait_voice(0.3)
        s3 = "The short answer: it depends on the data, and the simplest rule is hard to beat."
        self.speak(s3)
        self.play(FadeIn(para(s3, 60, 30, align=ORIGIN).move_to([0, -3.0, 0])), run_time=0.6)
        self.wait_voice(0.8)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)
        self.wait(0.2, frozen_frame=True)


class P1(Topic):
    n, title, sub = 1, "Four open datasets", "From Lithuania's open data portal, turned into forecasting panels"

    def body(self):
        # NVSC on the map
        sh = Shot("ltmap", 1.0, (0, 0.2))
        self.add(sh, sh.t, sh.o)
        self.say("All four datasets come from Lithuania's open data portal, get.data.gov.lt.", sh.show(), sh.to(3.0))
        nv = F.data("panel_dims")["NVSC"]["months"]  # the panel itself; Table 3 counts the 187 months left after the 12 lag months
        top = sorted(S.TOTALS, key=lambda n: -S.TOTALS[n]["nvsc"])
        names = [n for n in top if n in SHORT][:5]
        rise = lambda t: 0.05 + S.ss((t - 0.5) / 3.5)
        labs = VGroup()
        for n in names:
            lab = txt(SHORT[n], 24, WHITE, True)
            halo(lab)
            lab.add_updater(lambda m, n=n: m.move_to(sh.P(S.centre(n, rise(sh.t.get_value()) * S.H_NVSC[n])) + UP * 0.32))
            labs.add(lab)
        self.say(f"NVSC counts *infectious-disease cases* per municipality, diagnosis and month: {nv} months in the panel. Height shows all cases since the start.",
                 sh.to(7.0), FadeIn(labs))
        self.say("Most cases are reported in the big cities, so the counts differ a lot between municipalities.", sh.to(S.LTMAP_T - 0.05))
        # BPC
        b = Shot("ltmap_bpc", 1.0, (0, 0.2))
        self.add(b, b.t, b.o)
        for lab, n in zip(labs, names):
            lab.clear_updaters()
            lab.add_updater(lambda m, n=n: m.move_to(b.P(S.centre(n, 0.05 + S.H_NVSC[n] + (S.H_BPC[n] - S.H_NVSC[n]) * S.ss((b.t.get_value() - 0.5) / 3.0))) + UP * 0.32))
        self.play(b.show(0.01), run_time=0.05)
        self.remove(sh)
        bp = int(F.chars("BPC category")["periods_total"])
        self.say(f"BPC counts *112 emergency calls* per municipality and event type, but only {bp} usable months.", b.to(S.BPC_T - 0.05))
        self.say("With so short a history, BPC is the most uncertain of the four panels.", extra=0.3)
        labs.clear_updaters()
        self.swap([labs], b.hide())
        # KET growth
        k = F.data("ket_national")
        c = k["cases"]
        growth = round((sum(c[-12:]) / 12) / (sum(c[:12]) / 12))
        years = round((len(c) - 12) / 12)  # from the first year's average to the last year's
        ymax = max(c) * 1.1
        pl = Plot(k["labels"], ymax, box=(-5.6, -2.2, 6.0, 2.2), every=1, yticks=nice_ticks(ymax))
        ln = pl.line(c, YEL, 5)
        cap = txt("Traffic-offence citations per month, all of Lithuania", 24, GREY).move_to([0.2, 2.75, 0])
        self.say(f"KET counts *traffic-offence citations* per legal article. They grew about {fx.words(growth)}-fold in {fx.words(years)} years.",
                 FadeIn(pl), FadeIn(cap), Create(ln, run_time=3))
        self.say("A strong trend like this is hard for some models, as part 6 will show.", extra=0.3)
        self.swap([pl, ln, cap])
        # NOTAM airspace
        a = Shot("airspace", 1.0, (0, 0.2))
        self.add(a, a.t, a.o)
        days = S.ZONES["days"]
        dlab = [halo(txt(days[d], 28, WHITE, True).move_to([5.2, 2.7, 0])) for d in range(S.AIR_START, S.AIR_START + S.AIR_DAYS)]
        nlab = [halo(txt(f"{sum(S.airspace_state(d))} zones active", 26, RED).move_to([5.2, 2.15, 0])) for d in range(S.AIR_START, S.AIR_START + S.AIR_DAYS)]
        sw = [Swap(dlab, lambda: S.air_day(a.t.get_value()) - S.AIR_START), Swap(nlab, lambda: S.air_day(a.t.get_value()) - S.AIR_START)]
        self.add(*sw)
        self.say("NOTAM records which *military airspace zones* are active on each day. Red zones are active.", a.show(), a.to(6.0))
        nz = len(S.ZONES["zones"]) + len(S.ZONES["missing_zones"])
        self.say(f"There are {nz} zones; the circles come from the published notices, and {len(S.ZONES['missing_zones'])} zones without a circle are not drawn.", a.to(11.0))
        self.say("This panel is daily, and the question is yes or no: will the zone be active?", a.to(S.AIR_T - 0.05))
        self.swap([*sw], a.hide())
        # cleaning
        nvd = F.data("nvsc_national")
        cc = nvd["cases"]
        ymax = max(cc) * 1.1
        pl = Plot(nvd["labels"], ymax, box=(-5.6, -2.2, 6.0, 2.2), every=2, yticks=nice_ticks(ymax))
        ln = pl.line(cc, GREEN, 4)
        i0, i1 = pl.index("2020-03"), pl.index("2021-12")
        band = Rectangle(width=pl.X(i1) - pl.X(i0), height=4.4, stroke_width=0, fill_color=RED, fill_opacity=0.15).move_to([(pl.X(i0) + pl.X(i1)) / 2, 0, 0])
        covid = txt("COVID-19", 24, RED, True).next_to(band, UP, buff=0.05)
        cap = txt("Infectious-disease cases per month, all of Lithuania", 24, GREY).move_to([0.2, 2.75, 0])
        self.say("Cleaning had to handle a reporting outage, partly downloaded months, invalid values and the real *COVID-19 drop*.",
                 FadeIn(pl), FadeIn(cap), Create(ln, run_time=3), FadeIn(band), FadeIn(covid), extra=0.3)
        self.swap([pl, ln, band, covid, cap])
        rows = {p: int(F.chars(p)["rows_train"] + F.chars(p)["rows_test"]) for p in fx.PANELS}
        lo, hi = min(rows.values()), max(rows.values())
        self.say(f"So: four datasets, six panels from {lo:,} rows to over {hi // 10**6} million, and one shared forecasting protocol.", FadeIn(cards(0.95).move_to([0, 0.3, 0])), extra=0.5)
