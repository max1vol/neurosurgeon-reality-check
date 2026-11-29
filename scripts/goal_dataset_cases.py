"""Additional public-kit task templates for the goal-image dataset."""

from scripts.composition_cases import case, goal, part


def _train_cases():
    a, b, c, d = [.58, -.17], [.76, -.20], [.88, -.085], [.87, -.30]
    return (
        ("language", case(
            "ds_medium_bolt_only",
            "Insert the M24 bolt shank first into its matching hole. Leave the longer bolt where it is.",
            [part("medium", "bolt_m24x70", a, yaw=55), part("long", "bolt_m30x100", b, yaw=135)],
            [goal("medium", "bore_m24")], swap=True,
        )),
        ("geometry", case(
            "ds_largest_nut_edge",
            "Take the M36 nut resting on its side and seat it flat in the largest hex pocket.",
            [part("large", "nut_m36", b, "on_edge", 24), part("small", "nut_m24", a)],
            [goal("large", "hex_m36")], clutter=("washer_m16", "nut_m20"),
        )),
        ("composition", case(
            "ds_nut_and_washer_tray",
            "Put the hex nut and the flat washer in the tray in either order. Leave the bolt on the table.",
            [part("nut", "nut_m30", a), part("ring", "washer_m20", b), part("bolt", "bolt_m16x50", c)],
            [goal("nut", "tray"), goal("ring", "tray")], swap=True,
        )),
        ("composition", case(
            "ds_lying_then_standing",
            "Move the bolt lying on its side into the tray. Then put the bolt standing on its head into its matching round hole.",
            [part("side", "bolt_m24x70", c, yaw=80), part("upright", "bolt_m16x50", b, "standing")],
            [goal("side", "tray"), goal("upright", "bore_m16")], ordered=True, swap=True,
        )),
        ("language", case(
            "ds_small_ring_narrow_bore",
            "Use the smaller washer to cover the narrowest round hole. Keep the wider washer on the table.",
            [part("small", "washer_m20", a), part("large", "washer_m33", c)],
            [goal("small", "bore_m16")], swap=True,
        )),
        ("composition", case(
            "ds_sort_three_unordered",
            "Put the M24 nut in its hex pocket, the M16 bolt in its round hole, and the washer in the tray. Any order works.",
            [part("nut", "nut_m24", d), part("bolt", "bolt_m16x50", a), part("ring", "washer_m20", c)],
            [goal("nut", "hex_m24"), goal("bolt", "bore_m16"), goal("ring", "tray")],
        )),
        ("composition", case(
            "ds_middle_bore_stack",
            "Center the washer over the M24 hole, then insert the M24 bolt through it until the bolt head rests on the washer.",
            [part("ring", "washer_m33", a), part("bolt", "bolt_m24x70", b), part("nut", "nut_m24", d)],
            [goal("ring", "bore_m24"), goal("bolt", "bore_m24", on="ring")], ordered=True, swap=True,
        )),
        ("geometry", case(
            "ds_tray_nut_side",
            "Move the nut that is lying flat into the tray. Leave the nut standing on its side on the table.",
            [part("flat", "nut_m30", c), part("edge", "nut_m30", b, "on_edge", 40)],
            [goal("flat", "tray")], swap=True,
        )),
    )


def _test_cases():
    a, b, c, d = [.58, -.17], [.76, -.20], [.88, -.085], [.87, -.30]
    return (
        ("composition", case(
            "ds_three_bores_in_order",
            "Seat all three bolts in their matching round holes, in order from shortest to longest.",
            [part("long", "bolt_m30x100", c, yaw=115), part("short", "bolt_m16x50", a, "standing"),
             part("medium", "bolt_m24x70", b, yaw=60)],
            [goal("short", "bore_m16"), goal("medium", "bore_m24"), goal("long", "bore_m30")],
            ordered=True, swap=True,
        )),
        ("composition", case(
            "ds_cover_two_bores",
            "Cover the narrowest round hole with the smaller washer and the widest round hole with the larger washer. Either order is fine.",
            [part("small", "washer_m20", b), part("large", "washer_m33", a), part("nut", "nut_m36", d)],
            [goal("small", "bore_m16"), goal("large", "bore_m30")], swap=True,
        )),
        ("geometry", case(
            "ds_identical_nuts_two_places",
            "Put the M24 nut that is already flat into the tray, then lay the M24 nut standing on its side flat in the M24 hex pocket.",
            [part("edge", "nut_m24", a, "on_edge", 78), part("flat", "nut_m24", c)],
            [goal("flat", "tray"), goal("edge", "hex_m24")], ordered=True, swap=True,
        )),
        ("composition", case(
            "ds_stand_in_tray_and_seat_nut",
            "Leave the M24 bolt standing on its head in the tray and seat the M36 nut in its matching hexagonal recess. The washer stays on the table.",
            [part("bolt", "bolt_m24x70", a, yaw=70), part("nut", "nut_m36", d), part("ring", "washer_m33", c)],
            [goal("bolt", "tray", pose="standing"), goal("nut", "hex_m36")],
        )),
        ("geometry", case(
            "ds_stack_on_long_bolt",
            "Slide the wide washer down the shaft of the upright M30 bolt until it rests on the bolt head. Leave both bolts where they are.",
            [part("ring", "washer_m33", a), part("support", "bolt_m30x100", c, "standing"),
             part("other", "bolt_m24x70", b, yaw=30)],
            [goal("ring", on="support")],
        )),
        ("composition", case(
            "ds_pocket_then_tray_then_bore",
            "Seat the M30 nut in its pocket before placing the washer in the tray. Put the M30 bolt in its bore last.",
            [part("bolt", "bolt_m30x100", b, yaw=82), part("ring", "washer_m33", a), part("nut", "nut_m30", d)],
            [goal("nut", "hex_m30"), goal("ring", "tray"), goal("bolt", "bore_m30")], ordered=True, swap=True,
        )),
        ("language", case(
            "ds_identical_bolts_orientation",
            "Insert the M24 bolt lying on its side into the M24 hole. Leave the identical bolt standing on its head.",
            [part("side", "bolt_m24x70", c, yaw=125), part("stand", "bolt_m24x70", b, "standing")],
            [goal("side", "bore_m24")], swap=True,
        )),
        ("language", case(
            "ds_median_bolt",
            "Put the middle-length bolt in the tray, leaving the shortest and longest bolts where they are.",
            [part("medium", "bolt_m24x70", a, yaw=80), part("long", "bolt_m30x100", d, yaw=32),
             part("short", "bolt_m16x50", c, yaw=105)],
            [goal("medium", "tray")], swap=True,
        )),
    )


EXTRA_CASES = tuple((split, family, entry)
                    for split, cases in (("train", _train_cases()), ("test", _test_cases()))
                    for family, entry in cases)
