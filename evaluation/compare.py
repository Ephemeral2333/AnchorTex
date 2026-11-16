"""Export all-object, same-camera comparison sheets without selecting only successes."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--mode', default='restored_measured')
    args = parser.parse_args()
    names = json.loads((args.run/'protocol.json').read_text())['objects']
    assert names and len(names) == len(set(names))
    for view in (1, 7, 13):
        canvas = Image.new('RGB', (900, 240*len(names)), (235, 235, 235))
        draw = ImageDraw.Draw(canvas)
        for row, name in enumerate(names):
            filename = f'albedo_{view:03d}.png'
            paths = [args.baseline/'rendered/gt'/name/filename,
                args.baseline/'rendered/pred'/name/filename,
                args.run/'30k'/name/args.mode/'rendered_baseline_protocol'/filename]
            images = [Image.open(path).convert('RGBA') for path in paths]
            assert len(set(im.size for im in images)) == 1
            boxes = [im.getchannel('A').getbbox() for im in images]
            assert all(box is not None for box in boxes), f'Empty view: {name}'
            width, height = images[0].size
            crop = (max(0, min(b[0] for b in boxes)-15), max(0, min(b[1] for b in boxes)-15),
                min(width, max(b[2] for b in boxes)+15), min(height, max(b[3] for b in boxes)+15))
            draw.text((5, row*240+3), name, fill=(0, 0, 0))
            for column, (label, im) in enumerate(zip(('GT', 'PointDreamer', 'Candidate'), images)):
                tile = Image.new('RGBA', im.size, (235, 235, 235, 255))
                tile.alpha_composite(im)
                tile = tile.convert('RGB').crop(crop)
                tile.thumbnail((290, 205), Image.Resampling.LANCZOS)
                canvas.paste(tile, (column*300+(300-tile.width)//2, row*240+30+(205-tile.height)//2))
                draw.text((column*300+5, row*240+17), label, fill=(0, 0, 0))
        path = args.run/f'comparison_view{view:03d}.png'
        canvas.save(path)
        print(path)


if __name__ == '__main__': main()
