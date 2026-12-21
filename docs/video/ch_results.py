from base import *
import facts as fx

F = S.F
r3, pct, D = fx.r3, fx.pct, fx.display
TRAINED = S.SKY_METHODS


def claim(ok, what):
    """A sentence is only spoken if the data says it is true."""
    assert ok, f"claim not supported by the results: {what}"


def dotplot(panel, top=2.3, bottom=-2.2, x0=-2.6, x1=6.2):
    """One row per trained method: mean (dot) and min-max over seeds (line). Better is always to the right."""
    hib = F.higher_is_better(panel)
    ms = [m for m in TRAINED if m in F.methods(panel)]
    ms.sort(key=lambda m: F.seed(panel, m).mean, reverse=not hib)  # best last = bottom
    base_m, base = F.best(panel, "naive")
    vals = [F.seed(panel, m) for m in ms] + [base]
    best_v = max(v.mean for v in vals) if hib else min(v.mean for v in vals)
    span = abs(base.mean - best_v) * 3.2 or 0.05
    worst = best_v - span if hib else best_v + span  # left edge of the axis

    def X(v):
        u = (v - worst) / (best_v - worst)
        return x0 + (x1 - 0.5 - x0) * float(np.clip(u, -0.02, 1.02))

    g = VGroup()
    dy = (top - bottom) / max(len(ms) - 1, 1)
    for i, m in enumerate(ms):
        y = top - i * dy
        s = F.seed(panel, m)
        beats = (s.lo > base.mean) if hib else (s.hi < base.mean)
        col = GREEN if beats else (GREY if (s.mean > base.mean) == hib else RED)
        off = (s.mean < worst) if hib else (s.mean > worst)
        g.add(txt(D(m), 22, WHITE if beats else GREY).move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT))
        left, right = sorted((X(s.lo), X(s.hi)))  # the axis is flipped for RMSLE
        if off:
            left = max(left, x0 + 1.3)  # keep the "off scale" label clear of the line
        if right > left:
            g.add(Line([left, y, 0], [right, y, 0], color=col, stroke_width=4))
        g.add(Dot([X(s.mean), y, 0], 0.09, color=col) if not off else txt("◀ off scale", 20, RED).move_to([x0 + 0.6, y, 0]))
    bx = X(base.mean)
    g.add(DashedLine([bx, top + 0.35, 0], [bx, bottom - 0.25, 0], color=YEL, stroke_width=3))
    g.add(txt(f"{D(base_m)} {r3(base.mean)}", 22, YEL).move_to([bx, top + 0.42, 0]))
    g.add(txt("better →", 22, GREY).move_to([x1 - 0.3, bottom - 0.45, 0]))
    metric = "ROC AUC" if hib else "RMSLE"
    g.add(txt(f"{panel}: {metric}, mean and range over five seeds", 24, GREY).move_to([-6.4, 3.1, 0], aligned_edge=LEFT))
    return g


class P4(Topic):
    n, title, sub = 4, "Results", "Compared with the best naive rule, one step ahead, five seeds"

    def body(self):
        # NVSC
        p = dotplot("NVSC")
        claim(F.best("NVSC", "all")[0] == "XGBoost", "XGBoost best on NVSC")
        x = F.seed("NVSC", "XGBoost")
        self.say(f"On the long disease panel, *XGBoost* wins: RMSLE {r3(x.mean)}, {pct(F.skill('NVSC', 'XGBoost'), 1)} better than persistence.",
                 LaggedStart(*[FadeIn(m) for m in p], lag_ratio=0.03, run_time=2), extra=1.0)
        # NOTAM
        q = dotplot("NOTAM")
        claim(F.best("NOTAM", "all")[0] == "XGBoost", "XGBoost best on NOTAM")
        self.swap([p], FadeIn(q))
        self.say(f"On the daily airspace panel too: ROC AUC {r3(F.seed('NOTAM', 'XGBoost').mean)} against {r3(F.seed('NOTAM', 'yesterday-persistence').mean)} for yesterday's value.", extra=1.0)
        # KET article
        k = dotplot("KET article")
        pers = F.seed("KET article", "persistence").mean
        ms = [m for m in TRAINED if m in F.methods("KET article")]
        worse = [m for m in ms if F.seed("KET article", m).mean > pers]
        always = {m for m in ms if F.seed("KET article", m).hi < pers}
        claim(always == {"TabPFN-4", "TabPFN-3.5"}, "only TabPFN-4 and TabPFN-3.5 beat persistence in every run on KET article")
        self.swap([q], FadeIn(k))
        self.say(f"The trending traffic panel is harder. Persistence scores {r3(pers)}, and {fx.words(len(worse))} of {fx.words(len(ms))} trained models are worse.", extra=1.0)
        self.say(f"Only the pretrained TabPFN-4 and TabPFN-3.5 beat it, in every run: best {r3(F.seed('KET article', 'TabPFN-4').mean)}.", extra=0.5)
        # BPC category
        b = dotplot("BPC category")
        claim(F.best("BPC category", "naive")[0] == "series-mean" and F.best("BPC category", "all")[0] == "TabPFN-3.5", "BPC category ranking")
        n_test = int(F.chars("BPC category")["periods_test"])
        self.swap([k], FadeIn(b))
        self.say(f"On the short 112 panel, TabPFN-3.5 is {pct(F.skill('BPC category', 'TabPFN-3.5', 'best-naive'))} better than the series mean. "
                 f"With only {fx.words(n_test)} test months, treat that as exploratory.", extra=1.0)
        self.swap([b])
        # all panels at once
        sh = Shot("skyline", 1.0, (0, -0.1))
        self.add(sh, sh.t, sh.o)
        rows = VGroup()
        for r, pn in enumerate(S.SKY_PANELS):
            y = (r - (len(S.SKY_PANELS) - 1) / 2) * S.SKY_DY
            x = -(len(S.SKY_METHODS) - 1) / 2 * S.SKY_DX - 1.0
            lab = halo(txt(pn, 22, WHITE, True))
            lab.add_updater(lambda m, x=x, y=y: m.move_to(sh.P((x - 0.4, y, 0))))
            rows.add(lab)
        leg = VGroup(txt("height: skill over the best naive rule", 22, GREY), txt(f"green better · red worse · dark red beyond −{round(S.SKY_CLIP / S.SKY_SCALE * 100)}%", 22, GREY)).arrange(DOWN, buff=0.08).move_to([3.6, 2.85, 0])
        long_ok = all(F.best(pn, "all")[0] == "XGBoost" for pn in ("NVSC", "NOTAM", "KET part"))
        short_ok = all(F.best(pn, "all")[0] in ("TabPFN-3.5", "TabPFN-4") for pn in ("BPC category", "BPC leaf", "KET article"))
        claim(long_ok and short_ok, "trees lead on the long panels, foundation models on the short ones")
        self.say("Across all six panels, no method wins everywhere: trees lead on the long panels, the foundation models on the short ones.",
                 sh.show(), sh.to(5.0), FadeIn(rows), FadeIn(leg))
        h1 = {m: F.horizon("NVSC", m, 1) for m in TRAINED}
        h1 = {m: v for m, v in h1.items() if v is not None}
        order = sorted(h1, key=h1.get)
        claim(order[1] == "TabPFN-4", "TabPFN-4 second on NVSC at one month")
        sk = (F.horizon("NVSC", "persistence", 1) - h1["TabPFN-4"]) / F.horizon("NVSC", "persistence", 1) * 100
        self.say(f"Not in the chart: a single TabPFN-4 run with the full disease history came second, {pct(sk, 1)} better than persistence.", sh.to(S.SKY_T - 0.05))
        rows.clear_updaters()
        self.swap([rows, leg], sh.hide())


class P5(Topic):
    n, title, sub = 5, "Further ahead", "Direct forecasts 3, 6 and 12 months ahead, one seed each"

    def body(self):
        hs = [1, 3, 6, 12]
        skill = lambda m, h: None if F.horizon("NVSC", m, h) is None else (F.horizon("NVSC", "persistence", h) - F.horizon("NVSC", m, h)) / F.horizon("NVSC", "persistence", h) * 100
        series = {m: [skill(m, h) for h in hs] for m in ("XGBoost", "TabPFN-4")}
        top = max(v for s in series.values() for v in s if v is not None) * 1.25
        x0, x1, y0, y1 = -4.5, 4.5, -2.0, 2.2
        X = lambda i: x0 + (x1 - x0) * i / (len(hs) - 1)
        Y = lambda v: y0 + (y1 - y0) * v / top
        ax = VGroup(Line([x0 - 0.3, y0, 0], [x1 + 0.3, y0, 0], color=GREY), Line([x0 - 0.3, y0, 0], [x0 - 0.3, y1, 0], color=GREY),
                    *[txt(f"{h} month{'s' if h > 1 else ''}", 22, GREY).move_to([X(i), y0 - 0.35, 0]) for i, h in enumerate(hs)],
                    *[VGroup(txt(f"{v}%", 20, GREY).move_to([x0 - 0.75, Y(v), 0]), Line([x0 - 0.3, Y(v), 0], [x1 + 0.3, Y(v), 0], color=GREY, stroke_width=1, stroke_opacity=0.35))
                      for v in nice_ticks(top)],
                    txt("NVSC: skill over persistence", 24, GREY).move_to([0, 2.75, 0]))
        cols = {"XGBoost": GREEN, "TabPFN-4": YEL, "CatBoost": BLUE}
        lines = VGroup()
        for m, vs in series.items():
            pts = [[X(i), Y(v), 0] for i, v in enumerate(vs) if v is not None]
            lines.add(poly(pts, cols[m], 5), *[Dot(p, 0.09, color=cols[m]) for p in pts],
                      txt(D(m), 22, cols[m], True).move_to(np.array(pts[-1]) + RIGHT * 0.95))
        xs = series["XGBoost"]
        claim(xs[2] > xs[0], "skill grows from 1 to 6 months on NVSC")
        self.say(f"Further ahead, learned models gain more over persistence: on NVSC from {pct(xs[0])} one month ahead to {pct(xs[2])} six months ahead.",
                 FadeIn(ax), Create(lines, run_time=2.5), extra=0.8)
        if F.horizon("NVSC", "TabPFN-4", 12) is None:
            self.say("TabPFN-4 was not run at twelve months, so its line stops at six.")
        self.swap([ax, lines])
        # KET at three months
        rows = [("KET, 3 months ahead", "persistence", "best trained model")]
        for g in ("KET article", "KET part"):
            pv = F.horizon(g, "persistence", 3)
            best = min((m for m in TRAINED if F.horizon(g, m, 3) is not None), key=lambda m: F.horizon(g, m, 3))
            claim(pv < F.horizon(g, best, 3), f"persistence beats every model at 3 months on {g}")
            rows.append((g, r3(pv), f"{D(best)} {r3(F.horizon(g, best, 3))}"))
        tb = table(rows, (-5.6, -1.2, 2.0), 28, gap=0.8, colors=(None, YEL, None)).move_to([0, 0.6, 0])
        self.say("The exception: three months ahead on KET, persistence beat every model.", FadeIn(tb), extra=1.5)
