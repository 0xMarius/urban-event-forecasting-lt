from base import *
import facts as fx
from ch_results import claim

F = S.F
r3, pct, D = fx.r3, fx.pct, fx.display


def focus(modes, k):
    """Highlight mode k (or none with k=None): full outline and text, the others dimmed."""
    out = []
    for i, m in enumerate(modes):
        on = k is None or i == k
        out += [m[0].animate.set_stroke(opacity=1 if on else 0.25).set_fill(opacity=0.14 if on else 0.04), m[1].animate.set_opacity(1 if on else 0.3)]
    return out


class P6(Topic):
    n, title, sub = 6, "Why neural networks failed", "Extrapolation, instability and a limited context"

    def body(self):
        modes = VGroup(*[box(s, 3.6, 1.1, c, 28) for s, c in (("1  Extrapolation", RED), ("2  Instability", YEL), ("3  Limited context", PURP))]).arrange(RIGHT, buff=0.4).move_to([0, 2.85, 0])
        self.say("Three failure modes explain most of the misses.", LaggedStart(*[FadeIn(m, shift=DOWN * 0.2) for m in modes], lag_ratio=0.3, run_time=1.5))
        # 1 extrapolation, on the national traffic-offence series
        k = F.data("ket_national")
        c = k["cases"]
        t0 = k["periods"].index(k["test_from"])
        tmax = max(c[:t0])
        above = sum(v > tmax for v in c[t0:])
        claim(above > 0, "test values above the training maximum")
        ymax = max(c) * 1.45
        pl = Plot(k["labels"], ymax, box=(-5.6, -2.5, 6.0, 1.6), every=1, yticks=nice_ticks(ymax))
        kl = pl.line(c, YEL, 4)
        band = Rectangle(width=pl.X(len(c) - 1) - pl.X(t0), height=pl.Y(ymax) - pl.Y(tmax), stroke_width=0, fill_color=RED, fill_opacity=0.12)
        band.move_to([(pl.X(t0) + pl.X(len(c) - 1)) / 2, (pl.Y(tmax) + pl.Y(ymax)) / 2, 0])
        edge = DashedLine(pl.P(0, tmax), pl.P(len(c) - 1, tmax), color=GREY, stroke_width=2)
        lab = txt("above the training range", 22, RED).move_to([pl.X(t0) - 1.9, pl.Y(tmax) + 0.25, 0])
        self.say(f"First, *extrapolation*. On a trending panel, {fx.words(above)} of {fx.words(len(c) - t0)} test months lie above anything seen in training.",
                 *focus(modes, 0), FadeIn(pl), Create(kl, run_time=2), FadeIn(band), FadeIn(edge), FadeIn(lab), extra=0.5)
        n = len(c) - t0
        tree = poly([pl.P(t0 + i, min(c[t0 + i], tmax * 0.98)) for i in range(n)], GREEN, 5)
        slope = (c[t0 - 1] - c[t0 - 13]) / 12
        net = poly([pl.P(t0 + i, min(c[t0 - 1] + slope * 2.6 * (i + 1), ymax * 0.98)) for i in range(n)], RED, 5)
        leg = VGroup(txt("tree: stays at the edge", 22, GREEN), txt("linear output: shoots past it", 22, RED), txt("(illustration)", 20, GREY)).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([-2.3, 0.95, 0])
        self.say("Trees stay at the edge of the training range, but a neural network with a linear output can shoot far past it.", Create(tree), Create(net), FadeIn(leg), extra=0.5)
        self.swap([pl, kl, band, edge, lab, tree, net, leg])
        # 2 instability: five seeds on BPC leaf
        panel = "BPC leaf"
        ms = [m for m in S.SKY_METHODS if m in F.methods(panel) and len(F.seed_runs(panel, m)) == 5]
        runs = {m: F.seed_runs(panel, m) for m in ms}
        lo, hi = min(min(v) for v in runs.values()), max(max(v) for v in runs.values())
        x0, x1 = -3.0, 6.0
        X = lambda v: x0 + (x1 - x0) * (v - lo) / (hi - lo)
        g = VGroup()
        for i, m in enumerate(sorted(ms, key=lambda m: max(runs[m]) - min(runs[m]))):
            y = 1.5 - i * 0.36
            col = YEL if m == "TabNet" else GREY
            g.add(txt(D(m), 20, col).move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT), *[Dot([X(v), y, 0], 0.07, color=col) for v in runs[m]])
        g.add(txt(f"{panel}: RMSLE of each of the five seeds", 22, GREY).move_to([1.0, 2.0, 0]))
        yb = 1.5 - len(ms) * 0.36 + 0.1
        g.add(Line([x0, yb, 0], [x1, yb, 0], color=GREY, stroke_width=2), txt(r3(lo), 20, GREY).move_to([x0, yb - 0.25, 0]), txt(r3(hi), 20, GREY).move_to([x1, yb - 0.25, 0]))
        tn = runs["TabNet"]
        others = max(max(v) - min(v) for m, v in runs.items() if m != "TabNet")
        claim(max(tn) - min(tn) > 3 * others, "TabNet much less stable than every other model on BPC leaf")
        self.say(f"Second, *instability*. Over five seeds, TabNet's error on BPC leaf ranged from {r3(min(tn))} to {r3(max(tn))}; no other model varied by more than {r3(others)}.",
                 *focus(modes, 1), FadeIn(g), extra=1.0)
        self.swap([g])
        # 3 limited context
        seen, total = fx.TABPFN_CONTEXT[("TabPFN", "NVSC")]
        seen35, _ = fx.TABPFN_CONTEXT[("TabPFN-3.5", "NVSC")]
        claim(F.seed("NVSC", "TabPFN").mean > F.seed("NVSC", "persistence").mean, "TabPFN-2.5 behind persistence on NVSC")
        w = 11.6 / total
        rowsv = VGroup()
        for j, (name, k_) in enumerate(((D("TabPFN"), seen), ("TabPFN-3.5", seen35), ("TabPFN-4", total))):
            y = 1.0 - j * 0.9
            rowsv.add(txt(name, 22, WHITE).move_to([-5.9, y + 0.33, 0], aligned_edge=LEFT),
                      *[Rectangle(width=w * 0.8, height=0.3, stroke_width=0, fill_color=PURP if i >= total - k_ else "#2A2D36", fill_opacity=1).move_to([-5.8 + w * (i + 0.5), y, 0]) for i in range(total)])
        rowsv.add(txt(f"NVSC training months seen as context (of {total})", 22, GREY).move_to([0, 1.85, 0]))
        self.say(f"Third, *limited context*. TabPFN-2.5 saw only the last {seen} of {total} disease months and fell behind persistence.",
                 *focus(modes, 2), FadeIn(rowsv), extra=0.5)
        t4 = F.horizon("NVSC", "TabPFN-4", 1)
        loc = sorted(F.seed("NVSC", m).mean for m in ("TabPFN", "TabPFN-3.5"))
        claim(t4 < loc[0], "full-history TabPFN-4 better than the local versions on NVSC")
        self.say(f"With the full history, a single TabPFN-4 run reached {r3(t4)}, against {r3(loc[0])} to {r3(loc[1])} for the local versions.", extra=0.8)


class P7(Topic):
    n, title, sub = 7, "Weather", "Monthly weather added as features, one run"

    def body(self):
        panels = ["BPC category", "BPC leaf", "KET article", "KET part", "NVSC"]
        models = ["XGBoost", "Embedding MLP", "Regularized MLP", "TabNet", "FT-Transformer"]
        hdr = [txt("with weather", 22, GREY).move_to([-4.6, 2.2, 0])] + [txt(p, 22, GREY).move_to([-1.9 + 2.0 * j, 2.2, 0]) for j, p in enumerate(panels)]
        cells = VGroup(*hdr)
        worse_bpc = 0
        for i, m in enumerate(models):
            y = 1.5 - i * 0.62
            cells.add(txt(D(m), 24).move_to([-6.2, y, 0], aligned_edge=LEFT))
            for j, p in enumerate(panels):
                a, b = F.weather(p, m)
                col = GREEN if b < a - 0.0005 else (RED if b > a + 0.0005 else GREY)
                worse_bpc += p == "BPC category" and b > a
                ch = (a - b) / a * 100
                cells.add(txt(pct(abs(ch) if abs(ch) < 0.5 else ch), 24, col).move_to([-1.9 + 2.0 * j, y, 0]))  # no "-0%"
        cells.add(txt("RMSLE change when weather is added (positive = better)", 22, GREY).move_to([0, -1.75, 0]))
        claim(worse_bpc > len(models) / 2, "weather harmed most models on BPC category")
        nv = [abs(F.weather("NVSC", m)[0] - F.weather("NVSC", m)[1]) / F.weather("NVSC", m)[0] * 100 for m in models]
        claim(max(nv) < 10, "weather changed NVSC by less than ten percent for every model")
        self.say("Adding monthly weather changed little on NVSC, gave mixed results on KET and *harmed most models* on the short 112 panel.",
                 LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.01, run_time=2), extra=2.0)
        raw, n = F.significant("nvsc", "weather", adjusted=False)
        adj, _ = F.significant("nvsc", "weather", adjusted=True)
        bars = VGroup(txt(f"{raw} of {n:,}", 34, YEL, True).move_to([-2.5, -2.6, 0]), txt("before", 22, GREY).move_to([-2.5, -3.05, 0]),
                      txt(f"{adj} of {n:,}", 34, GREEN, True).move_to([2.5, -2.6, 0]), txt("after removing the season", 22, GREY).move_to([2.5, -3.05, 0]))
        self.swap([cells])
        big = VGroup(txt("significant weather–disease correlations", 28, WHITE).move_to([0, 1.6, 0]), *[b.shift(UP * 3.4) for b in bars])
        self.say(f"Weather and disease counts look related, {raw} of {n:,} correlations are significant, but once the season is removed, *none* are.", FadeIn(big), extra=1.0)
        self.say("So most of the apparent weather effect is shared seasonality. Note that the weather experiment is a single run.")


class Outro(Voiced):
    def construct(self):
        self.speak("To finish, four recommendations.")
        self.play(FadeIn(txt("Recommendations", 40, WHITE, True).move_to([-6.2, 3.1, 0], aligned_edge=LEFT)), run_time=0.5)
        recs = ["On long panels, use gradient-boosted trees such as *XGBoost*, and always compare with persistence and the series mean.",
                "On short panels, also try a pretrained foundation model such as *TabPFN*, and give it the *whole history*.",
                "Use neural networks trained from scratch only on long panels *without a strong trend*, and report several seeds.",
                "Treat weather and other outside data as hypotheses, and test them *after removing the season*."]
        for i, s in enumerate(recs):
            y = 2.0 - 1.15 * i
            self.speak(s)
            self.play(FadeIn(VGroup(txt(str(i + 1), 32, YEL, True).move_to([-6.0, y, 0]), para(s, 70, 26).move_to([-5.5, y, 0], aligned_edge=LEFT))), run_time=0.5)
            self.hold(0.9 + 0.2 * len(s.split()))
            self.wait_voice()
        self.wait(1.5, frozen_frame=True)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)
        cr = VGroup(txt("Forecasting urban events in Lithuania's regions", 34, WHITE, True), txt("Term paper · Marius Marmakas · Vytautas Magnus University", 24, GREY),
                    para("Data: get.data.gov.lt (Spinta). Municipality map: geoBoundaries gbOpen LTU ADM2, Open Database License, © OpenStreetMap contributors.", 80, 20, GREY, align=ORIGIN),
                    para("Made with Sculta, Jolteon, Manim and the Kokoro voice. Every number comes from the result files of the paper.", 80, 20, GREY, align=ORIGIN)).arrange(DOWN, buff=0.35)
        self.play(FadeIn(cr), run_time=0.8)
        self.wait(6, frozen_frame=True)
        self.play(FadeOut(cr), run_time=0.8)
        self.wait(0.3, frozen_frame=True)
