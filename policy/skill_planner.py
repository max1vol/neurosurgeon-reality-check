"""Offline vision-language planning over a small, typed robot skill interface."""
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path


@dataclass(frozen=True)
class Placement:
    part: str
    seat: str = ""
    on: str = ""
    pose: str = ""


def planner_request(instruction, objects, actions, required_seats, feedback):
    menu = [dict(id=name, **{key: value for key, value in asdict(step).items() if value})
            for name, step in actions.items()]
    return (
        "Select robot actions for every clause of the instruction. Use the marked objects in the live "
        "views on top and the matching goal views below. Object estimates can be noisy. Leave other "
        "objects in place. The pictures show the final state. The wording gives the order: "
        "'before doing X, do Y' means Y then X, and 'after doing X, do Y' means X then Y. "
        "A ring is a washer, a bore is a round hole, and a hex recess is a nut pocket. "
        "Choose at most one action per object. A bolt through a washer requires the washer action first. "
        "Cover every required destination. If the instruction gives an order, order the selected actions accordingly. "
        "When feedback reports a completed placement, plan only the remaining moves. "
        'Reply with a JSON array of action IDs in execution order, like ["a2","a1"], or [] if impossible.\n'
        f"Objects: {json.dumps(objects, separators=(',', ':'))}\n"
        f"Possible actions: {json.dumps(menu, separators=(',', ':'))}\n"
        f"Required destinations seen in the goal: {json.dumps(required_seats)}\n"
        f"Feedback: {json.dumps(feedback)}\n"
        f"Instruction: {instruction}"
    )


def fits_seat(model, seat):
    if seat is None:
        return True
    if model.kind == "washer":
        return seat.kind == "bolt" and (model.size >= 33 or seat.size == 16)
    return (model.kind, model.size) == (seat.kind, seat.size)


def fits_stack(bolt, washer):
    return bolt.size < washer.size < {16: 24, 24: 36, 30: 46}[bolt.size]


def parse_placements(response, actions, required_seats):
    response = response.strip()
    lines = response.splitlines()
    if lines and lines[0] in ("```", "```json") and lines[-1] == "```":
        response = "\n".join(lines[1:-1])
    data = json.loads(response)
    if not isinstance(data, list) or any(not isinstance(value, str) or value not in actions for value in data):
        raise ValueError("expected a JSON array of available action IDs")
    if len(data) > 4:
        raise ValueError("at most four placements per plan")
    steps = []
    allocated = {}
    for choice in data:
        step = actions[choice]
        if step.part in allocated:
            raise ValueError(f"one action is allowed for {step.part!r}")
        if step.on:
            if step.seat:
                if step.on not in allocated or allocated[step.on].seat != step.seat:
                    raise ValueError("first place the washer over the bore")
            elif step.on in allocated:
                raise ValueError("standing support must stay in place")
        if step.seat and step.seat != "tray" and not step.on and any(s.seat == step.seat for s in steps):
            raise ValueError("two independent objects cannot share a fixture seat")
        if any(other.on == step.part and not other.seat for other in steps):
            raise ValueError("standing support must stay in place")
        allocated[step.part] = step
        steps.append(step)
    missing = set(required_seats) - {step.seat for step in steps}
    if missing:
        raise ValueError(f"missing goal destinations {', '.join(sorted(missing))}")
    return steps


def load_planner():
    folder = Path(os.environ.get("RC_PLANNER_WEIGHTS") or Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "planner")
    if not folder.is_dir():
        raise ValueError(f"missing offline vision-language weights at {folder}")
    if os.environ.get("RC_PLANNER_BACKEND", "transformers") == "mlx":
        from mlx_vlm import generate, load
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config

        model, processor = load(str(folder))
        config = load_config(str(folder))

        def complete(request, image):
            prompt = apply_chat_template(processor, config, request, num_images=1)
            return generate(model, processor, prompt, [image], max_tokens=64, temperature=0.0).text

        return complete

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        folder, dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()

    def complete(request, image):
        if device == "cpu":
            image.thumbnail((768, 332))
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                   {"type": "text", "text": request}]}]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        return processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    return complete
