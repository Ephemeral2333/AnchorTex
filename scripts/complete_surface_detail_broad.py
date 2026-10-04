#!/usr/bin/env python3
"""Finish the authorized broad experiment after its active screen worker.

The frozen model/training runner is never edited. Each stage has a unique log,
failures halt dependent work, GPU commands run serially, and completion requires
all three seeds plus pure-input, artifact, and standard OBJ checks. This program
contains no claim of human visual preference and never submits external content.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_surface_detail_broad import check_sources
METHODS = ['M0', 'MQ', 'MB', 'MQB']
SCRIPT_NAMES = [
    'complete_surface_detail_broad.py', 'run_surface_detail_broad.py',
    'infer_surface_detail_study.py', 'check_surface_detail_broad_artifacts.py',
    'summarize_surface_detail_broad.py', 'summarize_surface_detail_broad_training.py',
    'summarize_surface_detail_broad_seeds.py', 'package_surface_detail_broad_models.py',
    'postprocess_surface_detail_broad_stage.py', 'validate_surface_detail_broad_blender.py',
    'evaluate_surface_detail_native_rois.py', 'audit_surface_detail_broad_inference.py']


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class Completion:
    def __init__(self, root):
        self.root = root.absolute()
        self.protocol = read(self.root / 'protocol.json')
        self.visual_protocol = ROOT / 'docs/experiments/surface_detail_broad_visual_protocol_v1.json'
        self.out = self.root / 'completion_pipeline'
        self.state = {'status': 'preparing', 'all_required_stages_completed': False,
                      'started_unix': time.time(), 'steps': [], 'human_visual_review_completed': False}
        self.sources = {}

    def save(self):
        write(self.out / 'status.json', self.state)

    def verify(self):
        check_sources(self.root)
        changed = [name for name, digest in self.sources.items()
                   if sha(ROOT / 'scripts' / name) != digest]
        if changed:
            raise RuntimeError('Completion pipeline sources changed: ' + str(changed))

    def command(self, label, argv):
        self.verify()
        if any(r['label'] == label for r in self.state['steps']):
            raise RuntimeError('Repeated stage requires explicit recovery: ' + label)
        log = self.out / 'logs' / (label + '.log')
        row = {'label': label, 'command': list(map(str, argv)), 'status': 'running',
               'started_unix': time.time(), 'log': str(log)}
        self.state['steps'].append(row)
        self.state['status'] = 'running'
        self.save()
        print(json.dumps({'started': label, 'log': str(log)}), flush=True)
        with log.open('x') as f:
            f.write('COMMAND ' + json.dumps(row['command']) + '\n')
            f.flush()
            result = subprocess.run(row['command'], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        row.update(status='completed' if result.returncode == 0 else 'failed',
                   returncode=result.returncode, elapsed_seconds=time.time() - row['started_unix'])
        self.save()
        print(json.dumps({k: v for k, v in row.items() if k != 'command'}), flush=True)
        if result.returncode:
            raise RuntimeError('Stage failed: ' + label + '; see ' + str(log))
        self.verify()

    def python(self, label, script, *args):
        self.command(label, [sys.executable, ROOT / 'scripts' / script, *args])

    def wait_screen(self):
        self.state['status'] = 'waiting_for_existing_screen_and_visual_workers'
        self.save()
        deadline = time.time() + 12 * 3600
        while True:
            self.verify()
            execution = read(self.root / 'execution.json')
            failed = [r['label'] for r in execution['runs'] if r['status'] == 'failed']
            visual_failure = self.root / 'visual_processing/FAILED.json'
            if failed or visual_failure.exists():
                raise RuntimeError('Existing worker failed: ' + str(failed) + '; visual=' + str(visual_failure.exists()))
            by_label = {r['label']: r['status'] for r in execution['runs']}
            screen_done = all(by_label.get(f'{m}_{step:06d}_render') == 'completed'
                              for m in METHODS for step in [16500, 33000])
            visual_done = all((self.root / 'visual_processing' / f'{m}_step_{step:06d}' / 'completed.json').is_file()
                              for m in METHODS for step in [16500, 33000])
            if screen_done and visual_done:
                break
            if time.time() > deadline:
                raise TimeoutError('Existing screen workers exceeded 12h; dependent work not started')
            time.sleep(30)
        self.state['screen_workers_complete_unix'] = time.time()
        self.save()

    def pure_input(self, step, methods, seeds):
        for seed in seeds:
            for method in methods:
                base = self.root / method if seed == self.protocol['seeds'][0] else self.root / 'seeds' / str(seed) / method
                dest = self.root / 'pure_input_audit' / str(seed) / method / f'step_{step:06d}'
                self.python(f'pure_{seed}_{method}_{step}', 'infer_surface_detail_study.py',
                            '--checkpoint', base / 'training' / f'checkpoint_step_{step:06d}.pt',
                            '--dataset', self.protocol['dataset'], '--objects', *self.protocol['validation'],
                            '--audit-no-labels', '--out', dest)

    def artifacts(self, step, methods, *, all_seeds=False):
        args = ['--root', self.root, '--step', str(step), '--require-variants', *methods,
                '--pure-input-root', self.root / 'pure_input_audit', '--check-checkpoint-state',
                '--out', self.root / 'qa' / f'artifacts_final_{step:06d}_' / ('all_seeds.json' if all_seeds else 'first_seed.json')]
        if all_seeds:
            args += ['--all-protocol-seeds', '--check-dataset-full']
        else:
            args += ['--seed', str(self.protocol['seeds'][0])]
        self.python(f'artifacts_{step}_' + ('all_seeds' if all_seeds else 'first_seed'),
                    'check_surface_detail_broad_artifacts.py', *args)

    def package(self, step, methods, qa_files):
        self.python(f'package_{step}', 'package_surface_detail_broad_models.py',
                    '--root', self.root, '--steps', str(step), '--methods', *methods,
                    '--blender-qa', *qa_files, '--include-baseline',
                    '--out', self.root / f'cloudcompare_models_step_{step:06d}')

    def training_summary(self, step, *, seed=None):
        base = self.root if seed is None else self.root / 'seeds' / str(seed)
        self.python(f'training_summary_{step}_{seed or self.protocol["seeds"][0]}',
                    'summarize_surface_detail_broad_training.py', '--root', base, '--step', str(step),
                    '--out', base / f'training_summary_step_{step:06d}')

    def run(self):
        if self.out.exists():
            raise FileExistsError('Existing completion state must be reviewed, not overwritten: ' + str(self.out))
        self.out.mkdir()
        (self.out / 'logs').mkdir()
        (self.out / 'sources').mkdir()
        for name in SCRIPT_NAMES:
            path = ROOT / 'scripts' / name
            self.sources[name] = sha(path)
            shutil.copy2(path, self.out / 'sources' / name)
        write(self.out / 'source_hashes.json', self.sources)
        self.save()
        try:
            self.wait_screen()
            self.pure_input(33000, METHODS, self.protocol['seeds'][:1])
            self.artifacts(33000, METHODS)
            self.training_summary(33000)
            qa33 = [self.root / 'viewer_qa' / f'{m}_step_033000' / 'blender_qa.json' for m in METHODS]
            self.python('summary_33000', 'summarize_surface_detail_broad.py', '--root', self.root,
                        '--steps', '33000', '--methods', *METHODS,
                        '--unsharp-root', self.root / 'controls/unsharp', '--blender-qa', *qa33)
            self.package(33000, METHODS, qa33)
            self.python('promote', 'run_surface_detail_broad.py', '--out', self.root, '--phase', 'promote')
            selected = read(self.root / 'promotion.json')['selected']
            independently_selected = read(self.root / 'summary/step_033000/candidate_selection.json')['extend_to_66000']
            if selected != independently_selected:
                raise RuntimeError('Independent promotion rankings disagree')
            self.state['selected'] = selected
            self.save()
            for method in ['MQ', 'MQB']:
                self.python(f'quality_weights_{method}_33000', 'audit_surface_detail_broad_inference.py',
                            '--checkpoint', self.root / method / 'training/checkpoint_step_033000.pt',
                            '--dataset', self.protocol['dataset'], '--device', 'cpu', '--threads', '2',
                            '--out', self.root / 'analysis_quality_weights' / method / 'step_033000')
            self.python('extend', 'run_surface_detail_broad.py', '--out', self.root, '--phase', 'extend')
            self.pure_input(66000, selected, self.protocol['seeds'][:1])
            self.artifacts(66000, selected)
            self.training_summary(66000)
            post = self.root / 'visual_processing/final_step_066000'
            self.python('visual_66000', 'postprocess_surface_detail_broad_stage.py', '--root', self.root,
                        '--step', '66000', '--methods', *selected, '--out', post)
            post_result = read(post / 'completed.json')
            if not post_result.get('passed'):
                raise RuntimeError('Final visual artifact processing did not pass')
            self.package(66000, selected, post_result['blender_qa_files'])
            self.python('confirm', 'run_surface_detail_broad.py', '--out', self.root, '--phase', 'confirm')
            self.pure_input(66000, selected, self.protocol['seeds'][1:])
            self.artifacts(66000, selected, all_seeds=True)
            for seed in self.protocol['seeds'][1:]:
                self.training_summary(66000, seed=seed)
            self.python('seed_confirmation', 'summarize_surface_detail_broad_seeds.py', '--root', self.root,
                        '--out', self.root / 'seed_confirmation_summary', '--require-complete')
            self.verify()
            execution = read(self.root / 'execution.json')
            if any(row['status'] != 'completed' for row in execution['runs']):
                raise RuntimeError('Runner contains an incomplete stage at finalization')
            (self.root / 'README.md').write_text('# 跨物体网络实验 v1\n\n'
                '自动训练、评价与产物检查已完成，视觉结论仍需结合全部物体查看。\n\n'
                '[33k四组比较](summary/step_033000/README.md) · '
                '[66k三组比较](summary/step_066000/README.md) · '
                '[三种子确认](seed_confirmation_summary/README.md) · '
                '[CloudCompare模型包](cloudcompare_models_step_066000/README.md) · '
                '[全部执行状态](completion_pipeline/status.json)\n\n'
                '33训练对象、9验证对象、52/54合格评价相机；全部54视角展示。当前历史full54集合不是全新外部测试集，数值优劣不等同于肉眼偏好。\n')
            (self.out / 'README.md').write_text('# 广泛物体实验自动阶段已完成\n\n'
                '完成四组33k比较、晋级三组66k及三个随机种子确认；全部纯输入推理、参数恢复、数据与模型包检查通过。\n\n'
                '数值结果不等同于肉眼偏好；此自动记录没有进行人工视觉验收。\n\n'
                '[33k全物体比较](../summary/step_033000/README.md) · '
                '[66k全物体比较](../summary/step_066000/README.md) · '
                '[多种子结果](../seed_confirmation_summary/README.md) · '
                '[标准模型包](../cloudcompare_models_step_066000/README.md)\n')
            execution.update(complete=True, completed_unix=time.time(),
                             completion_record=str(self.out / 'status.json'), human_visual_review_completed=False)
            write(self.root / 'execution.json', execution)
            self.state.update(status='completed_automatic_experiment_and_qa', all_required_stages_completed=True,
                              completed_unix=time.time(), human_visual_review_completed=False,
                              screen_model_package=str(self.root / 'cloudcompare_models_step_033000.zip'),
                              final_model_package=str(self.root / 'cloudcompare_models_step_066000.zip'),
                              confirmation_summary=str(self.root / 'seed_confirmation_summary/README.md'))
            self.save()
            print(json.dumps(self.state, ensure_ascii=False), flush=True)
        except BaseException as error:
            self.state.update(status='failed', error=str(error), traceback=traceback.format_exc(),
                              stopped_unix=time.time(), all_required_stages_completed=False)
            self.save()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'output/12_surface_detail_v1/broad_architecture_v1')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    task = Completion(args.root)
    check_sources(task.root)
    missing = [name for name in SCRIPT_NAMES if not (ROOT / 'scripts' / name).is_file()]
    if missing:
        raise FileNotFoundError('Required postprocessing tools not ready: ' + str(missing))
    if args.validate_only:
        print(json.dumps({'valid': True, 'root': str(task.root), 'scripts': SCRIPT_NAMES,
                          'train': len(task.protocol['train']), 'validation': len(task.protocol['validation']),
                          'seeds': task.protocol['seeds'], 'no_jobs_started': True}))
        return
    with (task.root / 'completion_pipeline.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        task.run()


if __name__ == '__main__':
    main()
