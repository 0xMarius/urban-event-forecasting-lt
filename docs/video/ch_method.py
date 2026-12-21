from base import *
import facts as fx

F = S.F


class P2(Topic):
    n, title, sub = 2, "How the forecasts were tested", "Same features, same split and the same metric for every method"

    def body(self):
        # the panel as a cube
        sh = Shot("cube", 0.82, (0, -0.35))
        self.add(sh, sh.t, sh.o)
        d = F.data("panel_dims")["NVSC"]
        nx, ny, nz = S.CUBE
        lab = lambda s, p, d: txt(s, 26, GREY, True).move_to(sh.P(p) + d)
        axes = VGroup(lab("months →", S.cube_cell(nx // 2, ny - 1, 0), DOWN * 0.55), lab("municipalities", S.cube_cell(nx - 1, ny // 2, nz // 2), RIGHT * 1.6),
                      lab("diagnoses", S.cube_cell(0, ny - 1, nz // 2), LEFT * 1.3))
        dims = txt(f"NVSC: {d['munis']} municipalities × {d['diagnoses']} diagnoses × {d['months']} months  (a sample is drawn)", 24, GREY).move_to([0, 2.75, 0])
        self.say("Each dataset becomes a *panel*: one value per series and period.", sh.show(), sh.to(2.2), FadeIn(axes), FadeIn(dims))
        self.say("One series is one row through time: here, one diagnosis in one municipality.", sh.to(S.CUBE_T - 0.05))
        self.swap([axes, dims], sh.hide())
        # one real series
        s = F.data("nvsc_series")
        c, labels = s["cases"], s["labels"]
        ymax = max(c) * 1.15
        pl = Plot(labels, ymax, box=(-5.6, -2.0, 6.0, 2.2), every=2, yticks=nice_ticks(ymax))
        ln = pl.line(c, WHITE, 3)
        cap = txt("Cases per month of one diagnosis in Vilnius (bacterial intestinal infection)", 24, GREY).move_to([0.2, 2.75, 0])
        self.say("Every feature is computed from *earlier periods only*: lags, rolling means and the calendar month.", FadeIn(pl), FadeIn(cap), Create(ln, run_time=2.5))
        k = ValueTracker(30)
        win = always_redraw(lambda: VGroup(
            Rectangle(width=pl.X(int(k.get_value())) - pl.X(int(k.get_value()) - 12), height=4.2, stroke_width=0, fill_color=BLUE, fill_opacity=0.18)
            .move_to([(pl.X(int(k.get_value())) + pl.X(int(k.get_value()) - 12)) / 2, 0.1, 0]),
            Dot(pl.P(int(k.get_value()), c[int(k.get_value())]), 0.1, color=YEL)))
        self.say("The blue window is what the model may see; the yellow point is what it must predict.", FadeIn(win), k.animate(run_time=4, rate_func=linear).set_value(90))
        self.remove(win)
        t0 = s["periods"].index(s["test_from"])
        split = VGroup(DashedLine([pl.X(t0), -2.0, 0], [pl.X(t0), 2.2, 0], color=YEL), txt("test", 24, YEL, True).move_to([(pl.X(t0) + 6.0) / 2, 1.95, 0]),
                       txt("training", 24, GREY, True).move_to([(pl.X(t0) - 5.6) / 2, 1.95, 0]))
        self.say("The latest *twenty percent* of periods are the test set, forecast one step at a time.", FadeIn(split))
        mean = sum(c[:t0]) / t0
        pers = pl.line(s["persistence"], RED, 4, start=t0)
        sm = DashedLine(pl.P(t0, mean), pl.P(len(c) - 1, mean), color=PURP, stroke_width=4)
        leg = VGroup(txt("persistence", 22, RED), txt("series mean", 22, PURP)).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([1.85, 0.75, 0], aligned_edge=LEFT)
        self.say("Two naive rules set the bar: *persistence* repeats the last value, the *series mean* repeats the average.", Create(pers), Create(sm), FadeIn(leg), extra=0.5)
        xg = pl.line(s["xgboost"], GREEN, 4, start=t0)
        self.say("A trained model, here XGBoost in green, has to beat both rules to be worth its complexity.", Create(xg))
        self.swap([pl, ln, cap, split, pers, sm, leg, xg])
        # metrics
        f = MathTex(r"\mathrm{RMSLE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}\bigl(\log(1+\hat y_i)-\log(1+y_i)\bigr)^2}").scale(1.1).move_to([0, 1.0, 0])
        self.say("Errors are measured as *RMSLE*, the RMSE of log1p counts, so small and large series count alike. Lower is better.", Write(f, run_time=2), extra=0.5)
        auc = txt("NOTAM: ROC AUC, higher is better", 30, RED, True).move_to([0, -0.9, 0])
        self.say("For NOTAM, which is yes or no, the metric is *ROC AUC*, where higher is better.", FadeIn(auc))
        seeds = VGroup(*[Dot([x, -1.9, 0], 0.13, color=BLUE) for x in np.linspace(-1.2, 1.2, 5)])
        self.say(f"Each model was trained with {fx.words(5)} random seeds, so *run-to-run variation* is visible.", LaggedStart(*[GrowFromCenter(d_) for d_ in seeds], lag_ratio=0.3))


class P3(Topic):
    n, title, sub = 3, "Three kinds of models", "Trees, neural networks trained from scratch, and a pretrained foundation model"

    def body(self):
        # trees: an illustration of a step-function fit that stops at the training range
        ax = VGroup(Line([-5.5, -2.0, 0], [5.5, -2.0, 0], color=GREY), Line([-5.5, -2.0, 0], [-5.5, 2.2, 0], color=GREY))
        xs = np.linspace(-5.3, 1.5, 28)
        rng = np.random.default_rng(3)
        ys = -1.6 + 0.42 * (xs + 5.3) + rng.normal(0, 0.18, xs.size)
        pts = VGroup(*[Dot([x, y, 0], 0.06, color=WHITE) for x, y in zip(xs, ys)])
        edges = np.linspace(-5.3, 1.5, 8)
        lv = [ys[(xs >= a) & (xs <= b)].mean() for a, b in zip(edges, edges[1:])]
        step_pts = []
        for (a, b), v in zip(zip(edges, edges[1:]), lv):
            step_pts += [[a, v], [b, v]]
        step_pts += [[5.3, lv[-1]]]
        tree = poly(step_pts, GREEN, 5)
        future = Rectangle(width=3.8, height=4.2, stroke_width=0, fill_color=YEL, fill_opacity=0.08).move_to([3.4, 0.1, 0])
        note = VGroup(txt("illustration", 22, GREY), txt("beyond the training range", 22, YEL)).arrange(DOWN, buff=0.1).move_to([3.4, 1.8, 0])
        self.say("Gradient-boosted trees, *XGBoost* and *CatBoost*, add up many small decision trees.", FadeIn(ax), LaggedStart(*[FadeIn(p) for p in pts], lag_ratio=0.03, run_time=1.5))
        self.say("Their forecast is a step function. Beyond the training range it stays flat at the edge.", Create(tree, run_time=2), FadeIn(future), FadeIn(note), extra=0.5)
        self.swap([ax, pts, tree, future, note])
        # neural networks trained from scratch
        nets = ["Embedding MLP", "Regularized MLP", "TabNet", "FT-Transformer", "TabM", "MLP-PLR"]
        row = VGroup(*[box(n, 3.4, 0.95, BLUE, 26) for n in nets]).arrange_in_grid(2, 3, buff=(0.35, 0.45)).move_to([0, 0.4, 0])
        self.say("*Neural networks trained from scratch*: two MLPs, TabNet, FT-Transformer, TabM and MLP-PLR.",
                 LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in row], lag_ratio=0.2, run_time=2))
        self.say("They learn everything from the panel itself, and with their default settings.")
        self.swap([row])
        # the foundation model
        core = VGroup(box("", 3.0, 1.6, PURP, 30), txt("TabPFN", 34, WHITE, True).shift(UP * 0.25), txt("pretrained", 24, GREY).shift(DOWN * 0.35)).move_to([1.0, 0.4, 0])
        rows = VGroup(*[Rectangle(width=2.6, height=0.18, stroke_width=0, fill_color=GREY, fill_opacity=0.8).move_to([-4.4, 1.6 - 0.28 * i, 0]) for i in range(9)])
        ctx = txt("context: training rows", 22, GREY).next_to(rows, UP, buff=0.15)
        q = Rectangle(width=2.6, height=0.18, stroke_width=0, fill_color=YEL, fill_opacity=1).move_to([-4.4, -1.4, 0])
        ql = txt("row to predict", 22, YEL).next_to(q, DOWN, buff=0.12)
        out = Dot([4.6, 0.4, 0], 0.16, color=YEL)
        ol = txt("forecast", 22, YEL).next_to(out, DOWN, buff=0.15)
        self.say("*TabPFN* is different: it was pretrained on synthetic tables and learns the new data from the rows it is given as context.",
                 FadeIn(core), FadeIn(rows), FadeIn(ctx), FadeIn(q), FadeIn(ql), extra=0.3)
        self.play(rows.animate.move_to(core).scale(0.3).set_opacity(0), q.animate.move_to(core).scale(0.3).set_opacity(0), FadeOut(ql), FadeOut(ctx), run_time=1.2)
        self.play(FadeIn(out, shift=RIGHT * 0.4), FadeIn(ol), run_time=0.6)
        vers = VGroup(box("TabPFN-2.5 local", 2.6, 1.1, PURP, 24, 11), box("TabPFN-3.5 local", 2.6, 1.1, PURP, 24, 11), box("TabPFN-4 hosted", 2.6, 1.1, YEL, 24, 11)).arrange(RIGHT, buff=0.5).move_to([0, -2.0, 0])
        self.say("The local versions could hold only part of the longest panel; TabPFN-4 ran on its provider's servers with the full history.",
                 LaggedStart(*[FadeIn(v, shift=UP * 0.2) for v in vers], lag_ratio=0.3, run_time=1.5), extra=0.3)
        self.say("All models got the same lag and calendar features, so the comparison is fair.")
