"""Custom manim8 builder for `attention_field`: a Gaussian attention field multiplies a pRF and pulls it.

Left: the visual field with fixation, the attention field centred on fixation (a wash and a ring at one
standard deviation), and pRFs as rings at one standard deviation: dashed where the pRF lies without attention,
solid where it lies with attention, joined by a line. Right: the profiles of the main pRF along the horizontal
meridian: the pRF without attention, the attention field, and their product (each scaled to a peak of 1), with
the shift of the centre marked.

Nothing is typed in. With a pRF N(mu_p, sigma_p) and an attention field N(0, sigma_a), the product is a
Gaussian with centre mu_p * sigma_a^2 / (sigma_a^2 + sigma_p^2) and variance
sigma_p^2 * sigma_a^2 / (sigma_p^2 + sigma_a^2). The pRFs and the range of sigma_a are in the project's
`data/parameters.json`; they are illustrative.

Parameters that `vary_parameter` drives:
  focus   0 to 1: the attention field narrows from `sigma_wide` to `sigma_narrow`, geometrically
  row     0 to 1: the other pRFs appear
  stage   0, 1, 2: which line of text is shown under the plot
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from manim import LEFT, RIGHT, VGroup

from scianim_bridge.components.base import ParametricComponent
from site_kit import Field, Kit, Panel, circle_points, clip01, corners, dashed_runs, dashes, declared, project_root, set_ink


def product(mu_p: float, sigma_p: float, sigma_a: float) -> tuple[float, float]:
    """Centre and standard deviation of N(mu_p, sigma_p) times N(0, sigma_a)."""
    va, vp = sigma_a**2, sigma_p**2
    return mu_p * va / (va + vp), math.sqrt(va * vp / (va + vp))


def build(scene: Any, object_id: str, tokens: Any, arguments: dict[str, Any], *, style_role: str | None = None,
          data: dict[str, Any] | None = None, equation: dict[str, Any] | None = None) -> ParametricComponent:
    kit = Kit(scene, tokens)
    spec = json.loads((project_root(scene) / arguments.get("parameters", "data/parameters.json")).read_text())
    extent = float(spec["field_extent_deg"])
    wide, narrow = float(spec["sigma_wide_deg"]), float(spec["sigma_narrow_deg"])
    main = spec["main_prf"]
    others = spec["other_prfs"]
    prf_role, field_role, base_role = "primary_signal", "theme_perception", "muted"

    # --- layout (frame 16 by 8) -------------------------------------------------------------------------------
    field = Field(kit, (-4.7, -0.45), 2.85, extent)
    x_lo, x_hi = (float(v) for v in arguments.get("x_range", (-3, 9)))
    panel = Panel(kit, 1.0, -2.0, 6.2, 3.5, (x_lo, x_hi), (0.0, 1.25))
    xs = np.linspace(x_lo, x_hi, 241)

    group = VGroup()
    wash = [kit.shape(field_role, 0.05) for _ in range(4)]
    group.add(*wash)
    group.add(field.outline(), field.fixation())
    field_ring = kit.path(field_role, 2.6)
    group.add(field_ring)

    def prf_marks() -> dict[str, Any]:
        marks = {"base": kit.path(base_role, 2.4), "link": kit.path("foreground", 2.0),
                 "ring": kit.path(prf_role, 3.4), "dot": kit.shape(prf_role)}
        group.add(marks["base"], marks["link"], marks["ring"], marks["dot"])
        return marks

    def place(marks: dict[str, Any], ecc: float, angle_deg: float, sigma_p: float, sigma_a: float, ink: float) -> None:
        angle = math.radians(angle_deg)
        ux, uy = math.cos(angle), math.sin(angle)
        mu, sd = product(ecc, sigma_p, sigma_a)
        dash = kit.units(13)
        dashes(marks["base"], dashed_runs(field.ring(ecc * ux, ecc * uy, sigma_p), dash, dash * 0.8))
        corners(marks["link"], [field.pt(ecc * ux, ecc * uy), field.pt(mu * ux, mu * uy)])
        corners(marks["ring"], field.ring(mu * ux, mu * uy, sd))
        corners(marks["dot"], circle_points(field.pt(mu * ux, mu * uy), kit.units(7), 25))
        marks["base"].set_stroke(opacity=ink)
        marks["link"].set_stroke(opacity=ink)
        marks["ring"].set_stroke(opacity=ink)
        marks["dot"].set_fill(opacity=ink)

    other_marks = [prf_marks() for _ in others]
    main_marks = prf_marks()

    # the plot
    group.add(panel.x_axis(tuple(arguments.get("x_ticks", (-2, 0, 2, 4, 6, 8))), arguments.get("x_label", "position (deg)")),
              panel.y_axis((0, 0.5, 1), arguments.get("y_label", "sensitivity (peak = 1)")))
    curve_field = kit.path(field_role, None)
    curve_base = kit.path(base_role, None)
    curve_prf = kit.path(prf_role, None)
    drop_base = kit.path(base_role, 1.8)
    drop_prf = kit.path(prf_role, 1.8)
    shift_line = kit.path("foreground", 2.4)
    shift_head = kit.shape("foreground")
    group.add(curve_field, curve_base, curve_prf, drop_base, drop_prf, shift_line, shift_head)

    # legend: two rows above the plot
    def key(x: float, y: float, role: str, text: str, dashed: bool = False) -> float:
        sample = kit.path(role, None)
        a, b = np.array([x, y, 0.0]), np.array([x + 0.55, y, 0.0])
        if dashed:
            dashes(sample, dashed_runs([a, b], kit.units(13), kit.units(10)))
        else:
            corners(sample, [a, b])
        label = kit.text(text, "caption", "foreground")
        label.next_to(b, RIGHT, buff=kit.units(12))
        group.add(sample, label)
        return float(label.get_right()[0])

    end = key(panel.left, panel.top + 0.92, base_role, arguments.get("key_base", "pRF without attention"), dashed=True)
    key(end + 0.45, panel.top + 0.92, prf_role, arguments.get("key_prf", "pRF with attention"))
    key(panel.left, panel.top + 0.47, field_role, arguments.get("key_field", "attention field"))

    label = kit.text(arguments.get("data_label", "simulation, illustrative parameters"), "caption", "secondary_text")
    label.move_to([7.6, 3.45, 0], aligned_edge=RIGHT)
    group.add(label)
    notes = [kit.text(text, "annotation", "foreground").move_to([panel.left + panel.width / 2, -3.6, 0])
             for text in arguments.get("notes", ("", "", ""))]
    group.add(*notes)
    readout_sigma, readout_shift = VGroup(), VGroup()
    group.add(readout_sigma, readout_shift)

    def rebuild(values: dict[str, float]) -> list[str]:
        focus = clip01(values["focus"])
        row = clip01(values.get("row", 0.0))
        stage = float(values.get("stage", 0.0))
        sigma_a = wide * (narrow / wide) ** focus

        # the attention field in the visual field: a wash of four discs and a ring at one standard deviation
        for disc, k in zip(wash, (0.5, 1.0, 1.5, 2.0), strict=True):
            corners(disc, circle_points(field.centre, min(k * sigma_a, extent) * field.per_degree, 73))
        inside = sigma_a < extent
        corners(field_ring, circle_points(field.centre, min(sigma_a, extent) * field.per_degree, 73))
        field_ring.set_stroke(opacity=1.0 if inside else 0.0)

        for marks, prf in zip(other_marks, others, strict=True):
            place(marks, prf["eccentricity_deg"], prf["angle_deg"], prf["sigma_deg"], sigma_a, row)
        mu_p, sigma_p = float(main["eccentricity_deg"]), float(main["sigma_deg"])
        place(main_marks, mu_p, main["angle_deg"], sigma_p, sigma_a, 1.0)

        # the profiles
        mu, sd = product(mu_p, sigma_p, sigma_a)
        corners(curve_field, panel.polyline(xs, np.exp(-(xs**2) / (2 * sigma_a**2))))
        dash = kit.units(13)
        dashes(curve_base, dashed_runs(panel.polyline(xs, np.exp(-((xs - mu_p) ** 2) / (2 * sigma_p**2))), dash, dash * 0.8))
        corners(curve_prf, panel.polyline(xs, np.exp(-((xs - mu) ** 2) / (2 * sd**2))))
        mark_y = 1.13
        corners(drop_base, [panel.pt(mu_p, 1.0), panel.pt(mu_p, mark_y + 0.04)])
        corners(drop_prf, [panel.pt(mu, 1.0), panel.pt(mu, mark_y + 0.04)])
        a, b = panel.pt(mu_p, mark_y), panel.pt(mu, mark_y)
        length = float(a[0] - b[0])
        tip = min(0.16, max(length, 1e-4))
        seen = clip01(length / 0.12)
        corners(shift_line, [a, b + RIGHT * tip * 0.8])
        corners(shift_head, [b, b + RIGHT * tip + np.array([0, tip * 0.42, 0]), b + RIGHT * tip - np.array([0, tip * 0.42, 0]), b])
        shift_line.set_stroke(opacity=seen)
        shift_head.set_fill(opacity=seen)

        text = kit.show(readout_shift, f"shift {mu_p - mu:.1f}°", "caption", "foreground")
        text.move_to(a + RIGHT * kit.units(16), aligned_edge=LEFT)
        text = kit.show(readout_sigma, f"attention field σ = {sigma_a:.1f}°", "caption", field_role)
        text.move_to([field.centre[0], -3.68, 0])

        for i, note in enumerate(notes):
            set_ink(note, clip01(1 - 2 * abs(stage - i)))
        return []

    parameters = {"focus": 0.0, "row": 0.0, "stage": 0.0}
    parameters.update(declared(data))
    rebuild(parameters)
    return ParametricComponent(object_id, "custom", group, text=None,
                               font_px=tokens.smallest_text_px("caption", "annotation", "tick_label", "axis_label"),
                               text_like=False, parameters=parameters, rebuild=rebuild)
