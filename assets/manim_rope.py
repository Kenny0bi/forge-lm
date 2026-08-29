"""RoPE: position becomes rotation, distance becomes angle.

The central mathematical idea in forge-lm's architecture, animated. A query
vector is rotated by its position times a per-frequency angle; attention
scores then depend only on the angle BETWEEN vectors, which is the relative
offset. Slide both tokens down the sequence and the score does not move.

    manim -qh --format=mp4 assets/manim_rope.py RopeRotation
"""

import numpy as np
from manim import (
    config, Scene, VGroup, Circle, Text, MathTex, Arrow, Angle, Line,
    FadeIn, FadeOut, Create, Transform, DecimalNumber, always_redraw,
    RIGHT, LEFT, UP, DOWN, ORIGIN, DEGREES,
    interpolate_color, ManimColor, ValueTracker,
)

BG = "#101418"
INK = "#e6edf3"
FAINT = "#7d8590"
GRID = "#30363d"
Q_COL = "#f59e0b"   # query: forge amber
K_COL = "#58a6ff"   # key: cool blue
OK = "#3fb950"

config.background_color = BG
MONO = "Menlo"

THETA = 0.55  # radians per position for the illustrated frequency


class RopeRotation(Scene):
    def construct(self):
        title = Text("RoPE: position becomes rotation", font=MONO,
                     font_size=27, color=INK).to_edge(UP, buff=0.45)
        self.play(FadeIn(title, shift=DOWN * 0.2), run_time=0.8)

        # ---- the unit circle where one channel pair lives
        circle = Circle(radius=1.55, color=GRID, stroke_width=2).shift(LEFT * 3.4 + DOWN * 0.4)
        c = circle.get_center()
        axes = VGroup(
            Line(c + LEFT * 1.9, c + RIGHT * 1.9, color=GRID, stroke_width=1.5),
            Line(c + DOWN * 1.9, c + UP * 1.9, color=GRID, stroke_width=1.5),
        )
        pair_label = MathTex(r"(x_{2i},\, x_{2i+1})\ \text{channel pair}",
                             font_size=30, color=FAINT).next_to(circle, DOWN, buff=0.4)
        self.play(Create(circle), Create(axes), FadeIn(pair_label), run_time=1.2)

        # ---- a query vector rotating as its position m advances
        m = ValueTracker(0.0)

        def q_vec():
            ang = m.get_value() * THETA
            return Arrow(c, c + 1.5 * np.array([np.cos(ang), np.sin(ang), 0]),
                         buff=0, color=Q_COL, stroke_width=5,
                         max_tip_length_to_length_ratio=0.14)

        q = always_redraw(q_vec)
        pos_label = VGroup(
            MathTex(r"m = ", font_size=34, color=INK),
            DecimalNumber(0, num_decimal_places=0, font_size=34, color=Q_COL),
        ).arrange(RIGHT, buff=0.15).next_to(circle, UP, buff=0.35)
        pos_label[1].add_updater(lambda d: d.set_value(m.get_value()))

        formula = MathTex(
            r"q_m = R_{m\theta}\, q", r"\qquad R_{m\theta} = \begin{pmatrix}"
            r"\cos m\theta & -\sin m\theta\\ \sin m\theta & \cos m\theta"
            r"\end{pmatrix}",
            font_size=32, color=INK,
        ).shift(RIGHT * 2.6 + UP * 1.4)
        self.play(FadeIn(q), FadeIn(pos_label), FadeIn(formula), run_time=1.0)
        self.play(m.animate.set_value(6), run_time=2.6,
                  rate_func=lambda t: t)
        self.wait(0.4)

        # ---- two tokens: score depends only on the angle between them
        m.set_value(5)
        k_off = ValueTracker(3.0)  # key position

        def k_vec():
            ang = k_off.get_value() * THETA
            return Arrow(c, c + 1.5 * np.array([np.cos(ang), np.sin(ang), 0]),
                         buff=0, color=K_COL, stroke_width=5,
                         max_tip_length_to_length_ratio=0.14)

        k = always_redraw(k_vec)

        def angle_arc():
            return Angle(k_vec(), q_vec(), radius=0.55, color=OK, stroke_width=4)

        arc = always_redraw(angle_arc)
        klabel = MathTex(r"k_n", font_size=32, color=K_COL).next_to(circle, RIGHT, buff=0.25).shift(UP * 0.9)
        qlabel = MathTex(r"q_m", font_size=32, color=Q_COL).next_to(circle, RIGHT, buff=0.25).shift(UP * 1.5)

        score = MathTex(
            r"q_m^{\top} k_n \;=\; g(q, k,\; m - n)",
            font_size=36, color=INK,
        ).shift(RIGHT * 2.6 + DOWN * 0.1)
        self.play(FadeIn(k), FadeIn(arc), FadeIn(qlabel), FadeIn(klabel),
                  FadeIn(score), run_time=1.0)

        note = Text("the attention score only sees the green angle: m - n",
                    font=MONO, font_size=19, color=OK).shift(RIGHT * 2.6 + DOWN * 1.0)
        self.play(FadeIn(note), run_time=0.7)
        self.wait(0.5)

        # ---- slide BOTH tokens forward: the angle (and score) never changes
        slide = Text("slide both tokens 4 positions down the sequence...",
                     font=MONO, font_size=19, color=FAINT).to_edge(DOWN, buff=0.55)
        self.play(FadeIn(slide), run_time=0.6)
        self.play(m.animate.set_value(9), k_off.animate.set_value(7),
                  run_time=2.4)
        unchanged = Text("...same angle, same score. distance is all that matters",
                         font=MONO, font_size=19, color=OK).to_edge(DOWN, buff=0.55)
        self.play(Transform(slide, unchanged), run_time=0.8)
        self.wait(0.8)

        # ---- end card
        self.play(FadeOut(slide), FadeOut(note), FadeOut(score), run_time=0.5)
        end = VGroup(
            MathTex(r"\text{absolute position } \rightarrow \text{ rotation}",
                    font_size=34, color=INK),
            MathTex(r"\text{relative distance } \rightarrow \text{ angle}",
                    font_size=34, color=Q_COL),
            Text("this is the position encoding inside forge-lm's attention",
                 font=MONO, font_size=17, color=FAINT),
        ).arrange(DOWN, buff=0.3).shift(RIGHT * 2.6 + DOWN * 0.4)
        self.play(FadeIn(end, shift=UP * 0.2), run_time=1.0)
        self.wait(1.8)
