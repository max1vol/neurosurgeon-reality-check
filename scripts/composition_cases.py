"""Public-kit practice scenes for language, skill composition, and pose transfer."""


def part(name, kit_id, xy, pose="lying", yaw=0):
    return {"id": name, "part": kit_id, "spawn": {"xy": xy, "jitter": [.008, .008],
                                                      "yaw_deg": yaw, "yaw_jitter_deg": 12, "pose": pose}}


def goal(part_id, seat=None, **options):
    result = {"part": part_id, **options}
    if seat:
        result["seat"] = seat
    return result


def case(name, instruction, parts, goals, *, ordered=False, swap=False, clutter=()):
    moved = {entry["part"] for entry in goals}
    supports = {entry.get("on") for entry in goals}
    seats = ["tray", "bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"]
    return {"task_id": name, "visibility": "public", "instruction": instruction, "parts": parts,
            "goals": goals, "ordered": ordered, "spawn_swap": swap,
            "clutter": [{"part": item} for item in clutter],
            "decoys": [{"part": entry["id"], "not_in": seats}
                       for entry in parts if entry["id"] not in moved | supports]}


def language_cases():
    short_long = [part("short_bolt", "bolt_m16x50", [.70, -.15]), part("long_bolt", "bolt_m24x70", [.70, -.34])]
    washer = [part("washer", "washer_m33", [.72, -.22])]
    bolt_nut = [part("bolt", "bolt_m16x50", [.70, -.15]), part("nut", "nut_m30", [.86, -.30])]
    tray_then_nut = [goal("bolt", "tray"), goal("nut", "hex_m30")]
    two_copies = [part("near_bolt", "bolt_m16x50", [.63, -.14]), part("far_bolt", "bolt_m16x50", [.75, -.34])]
    return [
        case("lang_short_only", "Set only the shorter of the two bolts down in the tray.",
             short_long, [goal("short_bolt", "tray")], swap=True),
        case("lang_long_only", "Set only the longer of the two bolts down in the tray.",
             short_long, [goal("long_bolt", "tray")], swap=True),
        case("lang_cover_narrow", "Lay the washer flat over the narrowest round opening in the fixture.",
             washer, [goal("washer", "bore_m16")]),
        case("lang_cover_wide", "Lay the washer flat over the widest round opening in the fixture.",
             washer, [goal("washer", "bore_m30")]),
        case("lang_before", "Before seating the nut in its matching hexagonal recess, put the short bolt in the tray.",
             bolt_nut, tray_then_nut, ordered=True),
        case("lang_after", "After seating the nut in its matching hexagonal recess, put the short bolt in the tray.",
             bolt_nut, tray_then_nut[::-1], ordered=True),
        case("lang_near_copy", "Of the two identical bolts, pick the one nearer the tray and put it inside.",
             two_copies, [goal("near_bolt", "tray")]),
        case("lang_far_copy", "Of the two identical bolts, pick the one farther from the tray and put it inside.",
             two_copies, [goal("far_bolt", "tray")]),
    ]


def composition_cases():
    a, b, c, d = [.58, -.17], [.76, -.20], [.88, -.085], [.87, -.30]
    short_long = [part("short", "bolt_m16x50", a), part("long", "bolt_m30x100", b)]
    bore_then_tray = [goal("short", "bore_m16"), goal("long", "tray")]
    small_large_nuts = [part("small", "nut_m24", a),
                        part("large", "nut_m36", b, {"lying": 3, "on_edge": 1})]
    ring = part("ring", "washer_m33", a)
    return [
        case("bore_before_tray", "Before setting the longest bolt in the tray, put the short one into its matching hole.",
             short_long, bore_then_tray, ordered=True),
        case("tray_before_bore", "The short one should end up in its matching hole, but first get the long one into the tray.",
             short_long, bore_then_tray[::-1], ordered=True),
        case("two_pockets", "The bigger hex nut goes in its socket. Once it’s seated, put the smaller nut in its own.",
             small_large_nuts, [goal("large", "hex_m36"), goal("small", "hex_m24")], ordered=True, swap=True),
        case("three_way_kit", "Start with the ring in the tray. Next seat the M24 bolt in its matching bore and finish with the M30 nut in its pocket.",
             [ring, part("bolt", "bolt_m24x70", b), part("nut", "nut_m30", c)],
             [goal("ring", "tray"), goal("bolt", "bore_m24"), goal("nut", "hex_m30")], ordered=True),
        case("mix_tray_pocket", "Clear the longer screw into the tray and nest the wider nut in the matching hex recess. Either order is fine. Leave their smaller counterparts on the table.",
             [*short_long, part("large_nut", "nut_m36", c), part("small_nut", "nut_m24", d)],
             [goal("long", "tray"), goal("large_nut", "hex_m36")]),
        case("cover_then_pin", "Cover the widest round opening with the loose ring, then lower the longest bolt through the ring so its head rests on it.",
             [ring, part("bolt", "bolt_m30x100", b)],
             [goal("ring", "bore_m30"), goal("bolt", "bore_m30", on="ring")], ordered=True),
        case("ring_over_standing", "Slip the loose ring over the exposed shaft of the head-down medium bolt without moving the bolt.",
             [ring, part("base", "bolt_m24x70", b, "standing")], [goal("ring", on="base")]),
        case("nearest_bolt_and_other", "Put the bolt closest to the robot base in the tray. Leave the other one out of the tray and put it in its matching hole.",
             [part("near", "bolt_m16x50", a), part("far", "bolt_m24x70", c)],
             [goal("near", "tray"), goal("far", "bore_m24")]),
    ]


def geometry_cases():
    a, b, c = [.62, -.11], [.83, -.13], [.73, -.30]
    clutter = ("nut_m12", "washer_m16", "nut_m20")
    return [
        case("g24_stand_bore", "Fit the bolt that is standing on its head, shank first, into the M24 bore.",
             [part("target", "bolt_m24x70", a, "standing"), part("decoy", "bolt_m16x50", c)],
             [goal("target", "bore_m24")], clutter=clutter),
        case("g30_side_bore", "Set the longer bolt upright in the widest round bore.",
             [part("target", "bolt_m30x100", c, yaw=145), part("decoy", "bolt_m24x70", a)],
             [goal("target", "bore_m30")], clutter=clutter),
        case("g24_edge_hex", "Lay the nut resting on a side flat into the smallest hex pocket.",
             [part("target", "nut_m24", a, "on_edge", 70), part("decoy", "nut_m30", b)],
             [goal("target", "hex_m24")], clutter=clutter),
        case("g36_flat_hex", "Seat the bigger nut flat in the hex recess that fits it.",
             [part("target", "nut_m36", b, yaw=25), part("decoy", "nut_m24", a)],
             [goal("target", "hex_m36")], clutter=clutter),
        case("g20_washer_tray", "Of the two washers, put the smaller one in the catch tray and leave the bigger one on the table.",
             [part("target", "washer_m20", a), part("decoy", "washer_m33", c)], [goal("target", "tray")]),
        case("g33_offset_cover", "Cover the M24 bore with the wider washer and leave the other pieces on the table.",
             [part("target", "washer_m33", b), part("small", "washer_m20", a), part("bolt", "bolt_m24x70", c)],
             [goal("target", "bore_m24")], clutter=clutter),
        case("g16_headstand_tray", "Leave the shorter bolt standing on its head in the tray.",
             [part("target", "bolt_m16x50", b, yaw=-35), part("decoy", "bolt_m24x70", c)],
             [goal("target", "tray", pose="standing")], clutter=clutter),
        case("g20_shank_stack", "Slip the smaller washer down the standing bolt’s shank until it rests on the head. Keep the bolt where it stands.",
             [part("target", "washer_m20", b), part("base", "bolt_m16x50", a, "standing"),
              part("decoy", "washer_m33", c)], [goal("target", on="base")]),
    ]


FAMILIES = {"language": language_cases, "composition": composition_cases, "geometry": geometry_cases}
