"""
Illustrations mathématiques du projet Smart Traffic Prediction.

La vidéo part des observations réelles de trafic, montre pourquoi une droite
simple ne suffit pas, puis explique les interactions heure × week-end, la
fonction de coût MSE, les gradients et les résultats obtenus.

=============================================================================
PROJET MACHINE LEARNING S3 — SMART TRAFFIC PREDICTION
Responsable de groupe : MAJOCH Yassmine | GLSID
  - MAJOCH Yassmine  | GLSID
  - KANBOUCH Ikram   | GLSID
  - MONYBE Lina      | CCN
  - CHATAR Imane     | CCN
=============================================================================

Rendu :
    manim -qm manim/scenes_math_regression_lineaire.py VideoMathematiqueComplete
"""

from manim import *
import numpy as np

# Volumes horaires moyens calculés sur le jeu de données UCI réel
HOURLY = [835, 516, 388, 371, 703, 2095, 4141, 4740, 4587, 4385,
          4185, 4466, 4718, 4715, 4932, 5241, 5664, 5310, 4264,
          3276, 2835, 2669, 2199, 1469]
WEEKDAY = [652, 397, 302, 362, 833, 2701, 5366, 6030, 5503, 4895,
           4378, 4633, 4855, 4859, 5153, 5593, 6189, 5785, 4434,
           3298, 2842, 2673, 2126, 1380]
WEEKEND = [1306, 805, 611, 394, 375, 639, 1089, 1589, 2339, 3112,
           3687, 4044, 4372, 4362, 4359, 4342, 4340, 4152, 3812,
           3220, 2815, 2658, 2384, 1699]


class VideoMathematiqueComplete(Scene):
    def make_axes(self):
        return Axes(
            x_range=[0, 24, 4], y_range=[0, 6500, 1000],
            x_length=10, y_length=5.2,
            axis_config={"color": GRAY_B, "include_ticks": True},
            tips=False,
        ).shift(DOWN * 0.35)

    def construct(self):
        # ---------------------------------------------------------- Ouverture
        title = Text("Smart Traffic Prediction", font_size=46, color="#7dd3fc")
        sub = Text("Régression linéaire développée from scratch", font_size=25, color=GRAY_B)
        source = Text("Données réelles : UCI Metro Interstate Traffic Volume",
                      font_size=18, color=GRAY)
        self.play(FadeIn(title), FadeIn(sub.shift(DOWN * 0.8)),
                  FadeIn(source.shift(DOWN * 1.5)))
        self.wait(1.5)
        self.play(FadeOut(title), FadeOut(sub), FadeOut(source))

        # -------------------------------------------- Les données réelles
        axes = self.make_axes()
        xlab = axes.get_x_axis_label(Text("Heure", font_size=16), direction=DOWN, buff=0.2)
        ylab = axes.get_y_axis_label(Text("Véhicules / h", font_size=16),
                                     direction=LEFT, buff=0.2)
        dots = VGroup(*[
            Dot(axes.c2p(h, v), radius=0.055, color=BLUE_D)
            for h, v in enumerate(HOURLY)
        ])
        self.play(Create(axes), FadeIn(xlab), FadeIn(ylab))
        self.play(LaggedStart(*[FadeIn(d, scale=0.3) for d in dots], lag_ratio=0.02))
        self.wait(0.6)

        peak_matin = SurroundingRectangle(VGroup(*dots[7:10]), color=YELLOW, buff=0.18)
        peak_soir = SurroundingRectangle(VGroup(*dots[16:20]), color=RED, buff=0.18)
        self.play(Create(peak_matin), Create(peak_soir))
        caption = Text("Deux pics : matin et soir", font_size=24, color=YELLOW).to_edge(UP)
        self.play(Write(caption))
        self.wait(1.2)
        self.play(FadeOut(VGroup(axes, xlab, ylab, dots, peak_matin, peak_soir, caption)))

        # ------------------------------- Modèle linéaire et features
        f_model = MathTex(r"\hat{y} = X \cdot W + b", font_size=42,
                          color="#7dd3fc").to_edge(UP)
        self.play(Write(f_model))

        axes2 = self.make_axes()
        naive = axes2.plot(lambda x: 3200, x_range=[0, 23], color=RED, stroke_width=4)
        naive_txt = Text("Une seule droite ne capte pas les deux pics",
                         font_size=20, color=RED).to_edge(DOWN)
        self.play(Create(naive), Write(naive_txt))
        self.wait(1)
        self.play(FadeOut(naive), FadeOut(naive_txt))

        f_feat = MathTex(
            r"\text{HourWeekend}_{h}=\mathbf{1}[Hour=h]\cdot\mathbf{1}[Weekend]",
            font_size=30, color="#7dd3fc").to_edge(UP)
        self.play(Transform(f_model, f_feat))

        curve_wd = axes2.plot(
            lambda x: np.interp(x, np.arange(24), WEEKDAY),
            x_range=[0, 23], color=BLUE, stroke_width=4)
        curve_we = axes2.plot(
            lambda x: np.interp(x, np.arange(24), WEEKEND),
            x_range=[0, 23], color=YELLOW, stroke_width=4)
        lab_wd = Text("Jours ouvrés", font_size=17, color=BLUE).to_corner(UR).shift(DOWN * 0.4)
        lab_we = Text("Week-end", font_size=17, color=YELLOW).next_to(lab_wd, DOWN, aligned_edge=LEFT)
        self.play(Create(curve_wd), FadeIn(lab_wd))
        self.play(Create(curve_we), FadeIn(lab_we))
        self.wait(1.2)
        self.play(FadeOut(VGroup(axes2, curve_wd, curve_we, lab_wd, lab_we, f_model)))

        # ---------------------------- Fonction de coût et descente
        cost = MathTex(
            r"J(W,b)=\frac{1}{2m}\sum_{i=1}^{m}\left(\hat y^{(i)}-y^{(i)}\right)^2",
            font_size=34, color="#7dd3fc").to_edge(UP)
        self.play(Write(cost))

        ca = Axes(
            x_range=[-3, 3, 1], y_range=[0, 9, 1],
            x_length=7, y_length=4.2,
            axis_config={"color": GRAY_B}, tips=False,
        ).shift(DOWN * 0.55)
        parab = ca.plot(lambda x: x ** 2, x_range=[-2.8, 2.8], color=BLUE_D, stroke_width=4)
        walker = Dot(ca.c2p(2.5, 6.25), color=RED, radius=0.13)
        self.play(Create(ca), Create(parab), FadeIn(walker))
        for xv in [2.0, 1.6, 1.25, 0.95, 0.7, 0.5, 0.35, 0.22, 0.12, 0.05]:
            self.play(walker.animate.move_to(ca.c2p(xv, xv ** 2)), run_time=0.3)

        grad = MathTex(r"\nabla_W J=\frac{1}{m}\,X^{T}(\hat y-y)",
                       font_size=38, color="#7dd3fc").to_edge(UP)
        self.play(Transform(cost, grad))
        self.wait(1)
        self.play(FadeOut(VGroup(ca, parab, walker, cost)))

        # ----------------------------- Dérivation des gradients (régression linéaire)
        # J = 1/(2m) * ||XW + b - y||^2
        # dJ/dW = 1/m * X^T (XW + b - y)
        # dJ/db = 1/m * sum(XW + b - y)
        e1 = MathTex(r"J = \frac{1}{2m} \sum (\hat y_i - y_i)^2", font_size=30, color="#7dd3fc")
        e2 = MathTex(r"\hat y_i = \mathbf{x}_i^T \mathbf{W} + b", font_size=30, color="#7dd3fc")
        e3 = MathTex(r"\frac{\partial J}{\partial W_j} = \frac{1}{m} \sum (\hat y_i - y_i) x_{ij}", font_size=30, color="#7dd3fc")
        e4 = MathTex(r"\frac{\partial J}{\partial b} = \frac{1}{m} \sum (\hat y_i - y_i)", font_size=30, color="#7dd3fc")
        steps = VGroup(e1, e2, e3, e4).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        steps.move_to(UP * 0.6)
        self.play(Write(e1))
        self.play(Write(e2))
        self.play(Write(e3))
        self.play(Write(e4))
        self.wait(0.8)

        final_der = MathTex(r"\nabla_W J = \frac{1}{m} X^T (\hat y - y), \quad \nabla_b J = \frac{1}{m} \sum (\hat y - y)",
                            font_size=34, color="#7dd3fc").next_to(steps, DOWN, buff=0.6)
        self.play(Write(final_der))
        box = SurroundingRectangle(final_der, color=GREEN, buff=0.2)
        self.play(Create(box))
        self.wait(1.2)
        self.play(FadeOut(VGroup(steps, final_der, box)))

        # --------------------------------------------- Descente de gradient vectorisée
        gd_title = Text("Descente de gradient vectorisée", font_size=30, color="#7dd3fc").to_edge(UP)
        self.play(Write(gd_title))
        
        w_eq = MathTex(r"W := W - \alpha \nabla_W J", font_size=38, color="#7dd3fc")
        b_eq = MathTex(r"b := b - \alpha \nabla_b J", font_size=38, color="#7dd3fc")
        vec_eq = VGroup(w_eq, b_eq).arrange(DOWN, buff=0.5)
        self.play(Write(w_eq))
        self.play(Write(b_eq))
        self.wait(1)
        
        # Animation du vecteur de poids qui converge (2D -> 3D pour Manim)
        vec_anim = VGroup()
        w_start = np.array([2.0, -1.5, 0.0])
        w_target = np.array([0.3, -0.2, 0.0])
        w_curr = w_start.copy()
        arrow = Arrow(ORIGIN, w_curr, color=BLUE, buff=0, stroke_width=6).shift(DOWN * 0.5)
        label = MathTex(r"W", font_size=28, color=BLUE).next_to(arrow.get_end(), RIGHT)
        vec_anim.add(arrow, label)
        self.play(FadeIn(vec_anim))
        
        for step in np.linspace(0, 1, 8):
            w_new = w_start + step * (w_target - w_start)
            new_arrow = Arrow(ORIGIN, w_new, color=BLUE, buff=0, stroke_width=6).shift(DOWN * 0.5)
            new_label = MathTex(r"W", font_size=28, color=BLUE).next_to(new_arrow.get_end(), RIGHT)
            self.play(Transform(arrow, new_arrow), Transform(label, new_label), run_time=0.3)
        
        self.play(FadeOut(VGroup(gd_title, vec_anim, w_eq, b_eq)))

        # --------------------------------------------- Résultats
        r1 = Text("R² : 0,8376  →  0,9349", font_size=34, color=GREEN_D)
        r2 = Text("RMSE : 801  →  507 véhicules/heure", font_size=27, color=BLUE_D)
        r3 = Text("Écart < 1 % avec Scikit-Learn", font_size=22, color=GRAY_B)
        end = VGroup(r1, r2, r3).arrange(DOWN, buff=0.55)
        self.play(FadeIn(end))
        self.wait(2.5)
        self.play(FadeOut(end))