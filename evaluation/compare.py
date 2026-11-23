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
    parser.add_argument('--postprocess', type=Path, help='已有后处理结果目录；指定后输出四列对比')
    parser.add_argument('--postprocess-mode', default='uv_projected')
    parser.add_argument('--out', type=Path, help='对比图保存目录，默认保存在 --run 下')
    parser.add_argument('--objects', nargs='+', help='只展示指定对象，默认展示该次运行的全部对象')
    parser.add_argument('--label', help='候选方法在对比图中的名称')
    parser.add_argument('--extra-mode', help='可选的第二个候选模式，例如第二个种子')
    parser.add_argument('--extra-label', default='Second candidate')
    args = parser.parse_args()
    names = json.loads((args.run/'protocol.json').read_text())['objects']
    assert names and len(names) == len(set(names))
    if args.objects is not None:
        if len(args.objects) != len(set(args.objects)) or not set(args.objects) <= set(names):
            parser.error('--objects must contain unique identities from the run protocol')
        names = args.objects
    if args.postprocess is not None:
        previous = json.loads((args.postprocess/'protocol.json').read_text())['objects']
        if not set(names) <= set(previous):
            parser.error('Selected objects are missing from the postprocess protocol')
    labels = ('GT', 'PointDreamer', 'Candidate') if args.postprocess is None else (
        'GT', 'PointDreamer', 'Postprocess', 'In-reconstruction')
    if args.label:
        labels = (*labels[:-1], args.label)
    if args.extra_mode:
        labels = (*labels, args.extra_label)
    output = args.out or args.run
    output.mkdir(parents=True, exist_ok=True)
    for view in (1, 7, 13):
        canvas = Image.new('RGB', (300*len(labels), 240*len(names)), (235, 235, 235))
        draw = ImageDraw.Draw(canvas)
        for row, name in enumerate(names):
            filename = f'albedo_{view:03d}.png'
            paths = [args.baseline/'rendered/gt'/name/filename,
                args.baseline/'rendered/pred'/name/filename]
            if args.postprocess is not None:
                paths.append(args.postprocess/'30k'/name/args.postprocess_mode/'rendered_baseline_protocol'/filename)
            paths.append(args.run/'30k'/name/args.mode/'rendered_baseline_protocol'/filename)
            if args.extra_mode:
                paths.append(args.run/'30k'/name/args.extra_mode/'rendered_baseline_protocol'/filename)
            images = []
            for path in paths:
                with Image.open(path) as image:
                    images.append(image.convert('RGBA'))
            assert len(set(im.size for im in images)) == 1
            boxes = [im.getchannel('A').getbbox() for im in images]
            assert all(box is not None for box in boxes), f'Empty view: {name}'
            width, height = images[0].size
            # 同一对象所有方法共用裁剪范围和缩放比例，避免单独放大某一列。
            crop = (max(0, min(b[0] for b in boxes)-15), max(0, min(b[1] for b in boxes)-15),
                min(width, max(b[2] for b in boxes)+15), min(height, max(b[3] for b in boxes)+15))
            draw.text((5, row*240+3), name, fill=(0, 0, 0))
            row_labels = list(labels)
            for offset, mode in enumerate([args.mode] + ([args.extra_mode] if args.extra_mode else [])):
                manifest = args.run/'30k'/name/mode/'complete.json'
                if manifest.exists() and json.loads(manifest.read_text()).get('status') == 'skipped_no_information':
                    row_labels[len(paths)-(2 if args.extra_mode else 1)+offset] = 'Skipped: original retained'
            for column, (label, im) in enumerate(zip(row_labels, images)):
                tile = Image.new('RGBA', im.size, (235, 235, 235, 255))
                tile.alpha_composite(im)
                tile = tile.convert('RGB').crop(crop)
                tile.thumbnail((290, 205), Image.Resampling.LANCZOS)
                canvas.paste(tile, (column*300+(300-tile.width)//2, row*240+30+(205-tile.height)//2))
                draw.text((column*300+5, row*240+17), label, fill=(0, 0, 0))
        path = output/f'comparison_view{view:03d}.png'
        canvas.save(path)
        print(path)


if __name__ == '__main__': main()
