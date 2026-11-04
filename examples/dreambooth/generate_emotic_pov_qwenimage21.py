"""Generate POV images for every person in EMOTIC with a trained Qwen-Image 2.1 LoRA.

Each person is annotated as the exo-ego-pov-pairs training inputs (and emotic_test_20_box) are: the whole image
scaled to fit a 2048 square on black (never cropped), a red box drawn clear of the person's EMOTIC body box, then the
square resized to `--resolution`, the size the LoRA was trained at.

    python generate_emotic_pov_qwenimage21.py --lora_path pytorch_lora_weights.safetensors --output_dir out --max_images 10
"""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from PIL import Image, ImageDraw


# Box style of ExoEgoDatasets/common.py (save_pair with jitter off), in pixels of a SIZE square
SIZE = 2048
MARGIN = 0.12  # box growth per side, as a fraction of the person's height
WIDTH_FRAC, WIDTH_MIN, WIDTH_MAX = 0.03, 6, 14  # line width, fraction of height clamped to pixels


def as_list(x):
    """scipy collapses single-element struct arrays; force them back into a list."""
    return list(x) if isinstance(x, (list, np.ndarray)) else [x]


def annotate(image, bbox, resolution):
    """Pad `image` to a SIZE square, outline `bbox` (source pixels) in red and resize to `resolution`.

    Returns the annotated image and the drawn outer box in SIZE-square pixels.
    """
    w, h = image.size
    s = SIZE / max(w, h)
    nw, nh = round(w * s), round(h * s)
    x, y = (SIZE - nw) // 2, (SIZE - nh) // 2
    square = Image.new("RGB", (SIZE, SIZE))
    square.paste(image.resize((nw, nh), Image.LANCZOS), (x, y))

    x1, y1, x2, y2 = bbox[0] * s + x, bbox[1] * s + y, bbox[2] * s + x, bbox[3] * s + y
    m = MARGIN * (y2 - y1)
    width = int(round(min(max(WIDTH_FRAC * (y2 - y1), WIDTH_MIN), WIDTH_MAX)))
    outer = [max(x1 - m - width, 0), max(y1 - m - width, 0), min(x2 + m + width, SIZE - 1), min(y2 + m + width, SIZE - 1)]
    ImageDraw.Draw(square).rectangle(outer, outline=(255, 0, 0), width=width)
    return square.resize((resolution, resolution), Image.LANCZOS), outer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--emotic_root", default="/scratch/hgm1g14/EMOTIC_PAMI")
    parser.add_argument("--pretrained_model_name_or_path", default="Qwen/Qwen-Image-2.1")
    parser.add_argument("--lora_path", required=True, help="LoRA .safetensors file, or the folder holding it.")
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument(
        "--prompt",
        default="Make the camera the POV perspective of the person in the red square, fisheye image",
        help="The training slurm script's validation prompt; exo-ego-pov-pairs captions end in ', fisheye image' for"
        " real footage.",
    )
    parser.add_argument("--negative_prompt", default=None, help="Only used when --true_cfg_scale > 1.")
    parser.add_argument("--true_cfg_scale", type=float, default=1.0)
    parser.add_argument("--num_inference_steps", type=int, default=40)
    parser.add_argument("--resolution", type=int, default=512, help="Input and output size; match --resolution of training.")
    parser.add_argument("--num_images_per_person", type=int, default=1, help="Image i uses seed `--seed + i`.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_images", type=int, default=None, help="Stop after generating this many images.")
    parser.add_argument("--shard", type=int, default=0, help="Process every `--num_shards`-th image, from this one.")
    parser.add_argument("--num_shards", type=int, default=1)
    return parser.parse_args()


def main(args):
    from diffusers import QwenImage21Pipeline

    root = Path(args.emotic_root)
    ann = sio.loadmat(root / "Annotations" / "Annotations" / "Annotations.mat", simplify_cells=True)
    # The archive unpacks to either emotic/<source> or emotic/emotic/<source>
    image_root = root / "emotic" / "emotic" if (root / "emotic" / "emotic").is_dir() else root / "emotic"
    records = [(split, rec) for split in args.splits.split(",") for rec in ann[split]][args.shard :: args.num_shards]

    pipe = QwenImage21Pipeline.from_pretrained(args.pretrained_model_name_or_path, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(args.lora_path)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    out = Path(args.output_dir)
    for split in args.splits.split(","):
        (out / split).mkdir(parents=True, exist_ok=True)
    metadata = open(out / f"metadata_shard{args.shard}.jsonl", "a")
    generated = 0
    for n, (split, rec) in enumerate(records):
        people = as_list(rec["person"])
        stems = [out / split / f"{Path(rec['filename']).stem}_person{j}" for j in range(len(people))]
        last = args.num_images_per_person - 1
        if all(Path(f"{s}_pov{last}.png").exists() for s in stems):
            continue  # finished by an earlier run
        image = Image.open(image_root / rec["folder"] / rec["filename"]).convert("RGB")

        for j, (person, stem) in enumerate(zip(people, stems)):
            bbox = [float(v) for v in person["body_bbox"]]
            annotated, drawn = annotate(image, bbox, args.resolution)
            annotated.save(f"{stem}_annotated.png")
            record = {"split": split, "folder": rec["folder"], "filename": rec["filename"], "person_idx": j}
            record.update(body_bbox=bbox, box_drawn=drawn, prompt=args.prompt, seed=args.seed)
            record.update(num_images=args.num_images_per_person, true_cfg_scale=args.true_cfg_scale)
            record.update(num_inference_steps=args.num_inference_steps, lora_scale=args.lora_scale)
            record.update(resolution=args.resolution, lora_path=str(args.lora_path))
            metadata.write(json.dumps(record) + "\n")
            metadata.flush()
            for i in range(args.num_images_per_person):
                pov = pipe(
                    prompt=args.prompt,
                    negative_prompt=args.negative_prompt,
                    image=annotated,
                    true_cfg_scale=args.true_cfg_scale,
                    num_inference_steps=args.num_inference_steps,
                    output_resolution=args.resolution,
                    generator=torch.Generator("cuda").manual_seed(args.seed + i),
                    attention_kwargs={"scale": args.lora_scale},
                ).images[0]
                pov.convert("RGB").save(f"{stem}_pov{i}.png")
                generated += 1
                if args.max_images and generated >= args.max_images:
                    return
        print(f"[shard {args.shard}] {n + 1}/{len(records)} images, {generated} POVs generated", flush=True)


if __name__ == "__main__":
    main(parse_args())
