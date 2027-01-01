"""Evaluate SmolVLM on deterministic, locally generated shape images."""
import argparse
import json
import platform
import re
import time
from pathlib import Path

from PIL import Image, ImageDraw

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464aeb3"
COLORS = {"red": "#dc2626", "green": "#16a34a", "blue": "#2563eb"}
SHAPES = ("circle", "square", "triangle")


def make_cases(folder):
    folder.mkdir(parents=True, exist_ok=True)
    cases = []
    for ci, (color, fill) in enumerate(COLORS.items()):
        for si, shape in enumerate(SHAPES):
            count = (ci + si) % 3 + 1
            image = Image.new("RGB", (512, 256), "white")
            draw = ImageDraw.Draw(image)
            for k in range(count):
                x = (k + 1) * 512 // (count + 1)
                y, r = 128, 50
                box = (x-r, y-r, x+r, y+r)
                if shape == "circle":
                    draw.ellipse(box, fill=fill)
                elif shape == "square":
                    draw.rectangle(box, fill=fill)
                else:
                    draw.polygon([(x, y-r), (x-r, y+r), (x+r, y+r)], fill=fill)
            path = folder / f"{color}_{shape}_{count}.png"
            image.save(path)
            for task, question, answer in [
                ("color", "What color are the shapes? Answer with one word.", color),
                ("shape", "What shape is shown? Answer with one word.", shape),
                ("count", "How many shapes are shown? Answer with one digit.", str(count)),
            ]:
                cases.append({"image": str(path), "task": task, "question": question, "expected": answer})
    return cases


def parse_answer(text, task):
    match = re.search(r"\b(red|green|blue|circle|square|triangle|[123]|one|two|three)\b", text.lower())
    if not match:
        return ""
    value = match.group(1)
    return {"one": "1", "two": "2", "three": "3"}.get(value, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--manual-seconds-per-image", type=float, default=30,
                        help="Hypothetical manual time, not measured")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor
    torch.set_num_threads(args.threads)
    cases = make_cases(args.output / "images")
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=args.offline)
    processor.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, local_files_only=args.offline).to("cpu").eval()
    load_seconds = time.perf_counter() - start
    rows = []
    for case in cases:
        with Image.open(case["image"]) as image:
            image = image.convert("RGB")
            start = time.perf_counter()
            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": case["question"]}]}]
            prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(text=prompt, images=[image], return_tensors="pt")
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=4, do_sample=False)
            answer = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:],
                                            skip_special_tokens=True)[0].strip()
            elapsed = time.perf_counter() - start
        parsed = parse_answer(answer, case["task"])
        row = dict(case, response=answer, parsed=parsed, correct=parsed == case["expected"], seconds=elapsed)
        row["image"] = str(Path(case["image"]).relative_to(args.output)).replace("\\", "/")
        rows.append(row)
        (args.output / "predictions.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
        print(f'{len(rows)}/{len(cases)} {case["task"]}: {answer!r} ({elapsed:.2f}s)', flush=True)
    inference_seconds = sum(r["seconds"] for r in rows)
    per_task = {t: {"correct": sum(r["correct"] for r in rows if r["task"] == t),
                    "total": sum(r["task"] == t for r in rows)} for t in ("color", "shape", "count")}
    summary = {
        "model": MODEL, "revision": getattr(model.config, "_commit_hash", None),
        "device": "cpu", "threads": args.threads, "image_splitting": False, "max_new_tokens": 4, "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "images": len(cases) // 3, "questions": len(cases), "correct": sum(r["correct"] for r in rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows), "per_task": per_task,
        "load_seconds": load_seconds, "inference_seconds": inference_seconds,
        "mean_seconds_per_question": inference_seconds / len(rows),
        "hypothetical_manual_seconds_per_image": args.manual_seconds_per_image,
        "hypothetical_manual_total_seconds": args.manual_seconds_per_image * (len(cases) // 3),
        "note": "Synthetic shapes only. Manual time is an assumption, not a measured human baseline. "
                "Inference timing includes input preparation and generation, excludes model load and image creation."
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    (args.output / "predictions.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
