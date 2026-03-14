import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Run the full CREMAD base->teacher->merge->eval pipeline with one command.')
    parser.add_argument('--gpu_ids', default='0', type=str, help='GPU ids passed to each internal main.py call.')
    parser.add_argument('--python_exec', default=sys.executable, type=str, help='Python executable used for subprocess calls.')
    parser.add_argument('--random_seed', default=0, type=int, help='Random seed shared across all stages.')
    parser.add_argument('--base_epochs', default=50, type=int, help='Epochs for the base CREMAD training stage.')
    parser.add_argument('--eval_num_views', default=5, type=int, help='Number of deterministic views for final CREMAD evaluation.')
    parser.add_argument('--log_root', default='logs', type=str, help='Directory where pipeline logs and summary are stored.')
    parser.add_argument('--run_name', default='', type=str, help='Optional run name. Defaults to a timestamped CREMAD pipeline folder.')
    return parser.parse_args()


def quote_command(cmd):
    return ' '.join(shlex.quote(str(part)) for part in cmd)


def run_and_log(cmd, log_path, cwd):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print('\n[Pipeline] Running: {}'.format(quote_command(cmd)), flush=True)
    print('[Pipeline] Logging to {}'.format(log_path), flush=True)

    with log_path.open('w', encoding='utf-8', buffering=1) as log_file:
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        return_code = process.wait()

    if return_code != 0:
        raise RuntimeError('Command failed with exit code {}: {}'.format(return_code, quote_command(cmd)))


def extract_last_saved_checkpoint(log_path, repo_root):
    pattern = re.compile(r'The best model has been saved at\s+(.+?)\.')
    last_match = None
    for line in log_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        match = pattern.search(line)
        if match:
            last_match = match.group(1).strip()
    if last_match is None:
        raise RuntimeError('Could not find a saved checkpoint path in {}'.format(log_path))
    checkpoint_path = Path(last_match)
    if not checkpoint_path.is_absolute():
        checkpoint_path = (repo_root / checkpoint_path).resolve()
    return checkpoint_path


def extract_final_accuracy(log_path):
    pattern = re.compile(r'Accuracy:\s*([0-9.]+),\s*accuracy_a:\s*([0-9.]+),\s*accuracy_v:\s*([0-9.]+)')
    for line in reversed(log_path.read_text(encoding='utf-8', errors='ignore').splitlines()):
        match = pattern.search(line)
        if match:
            return {
                'acc': float(match.group(1)),
                'audio_acc': float(match.group(2)),
                'visual_acc': float(match.group(3)),
            }
    raise RuntimeError('Could not find final Accuracy line in {}'.format(log_path))


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    run_name = args.run_name or 'cremad_pipeline_{}'.format(datetime.now().strftime('%Y%m%d_%H%M%S'))
    run_dir = (repo_root / args.log_root / run_name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    python_exec = args.python_exec
    base_log = run_dir / '01_base_train.log'
    teacher_log = run_dir / '02_visual_teacher.log'
    merge_log = run_dir / '03_merge.log'
    eval_log = run_dir / '04_final_eval.log'

    teacher_export_path = (repo_root / 'ckpt' / 'cremad_visual_teacher_best_pipeline.pth').resolve()
    merged_ckpt_path = (repo_root / 'ckpt' / 'cremad_merge_visual_teacher_pipeline.pth').resolve()

    base_cmd = [
        python_exec, '-u', 'main.py',
        '--train',
        '--dataset', 'CREMAD',
        '--gpu_ids', args.gpu_ids,
        '--fusion_method', 'concat',
        '--modulation', 'Ours',
        '--batch_size', '64',
        '--epochs', str(args.base_epochs),
        '--optimizer', 'sgd',
        '--learning_rate', '0.002',
        '--lr_decay_step', '30',
        '--lr_decay_ratio', '0.1',
        '--alpha', '0.8',
        '--random_seed', str(args.random_seed),
        '--use_cmob',
        '--use_contrastive',
        '--con_weight', '0.1',
        '--use_sample_weighting',
        '--focal_gamma_start', '0.0',
        '--focal_gamma_end', '2.0',
        '--sw_mode', 'prime_window',
        '--sw_k_threshold', '0.05',
        '--cremad_eval_sampling', 'uniform',
        '--cremad_eval_num_views', '1',
    ]
    run_and_log(base_cmd, base_log, repo_root)
    base_ckpt_path = extract_last_saved_checkpoint(base_log, repo_root)
    print('[Pipeline] Base checkpoint: {}'.format(base_ckpt_path), flush=True)

    teacher_cmd = [
        python_exec, '-u', 'main.py',
        '--train',
        '--stage2_tune',
        '--dataset', 'CREMAD',
        '--gpu_ids', args.gpu_ids,
        '--fusion_method', 'concat',
        '--modulation', 'Ours',
        '--batch_size', '64',
        '--optimizer', 'sgd',
        '--alpha', '0.8',
        '--random_seed', str(args.random_seed),
        '--stage2_init_ckpt', str(base_ckpt_path),
        '--stage2_target', 'visual',
        '--input_mask_mode', 'visual_only',
        '--stage2_unfreeze_scope', 'all_target',
        '--stage2_epochs', '12',
        '--stage2_lr', '0.00005',
        '--stage2_lr_decay_step', '5',
        '--stage2_lr_decay_ratio', '0.5',
        '--stage2_visual_ce_weight', '1.50',
        '--stage2_specialist_ce_weight', '0.40',
        '--stage2_kd_weight', '0.0',
        '--stage2_fused_consistency_weight', '0.0',
        '--stage2_temperature', '2.0',
        '--stage2_tune_shared_head',
        '--stage2_train_bias',
        '--stage2_save_metric', 'visual',
        '--stage2_acc_drop_tolerance', '-1',
        '--stage2_export_path', str(teacher_export_path),
        '--cremad_eval_sampling', 'uniform',
        '--cremad_eval_num_views', '1',
    ]
    run_and_log(teacher_cmd, teacher_log, repo_root)
    print('[Pipeline] Visual teacher checkpoint: {}'.format(teacher_export_path), flush=True)

    merge_cmd = [
        python_exec, 'merge_teacher_ckpt.py',
        '--base_ckpt', str(base_ckpt_path),
        '--visual_teacher_ckpt', str(teacher_export_path),
        '--visual_scope', 'all',
        '--output_ckpt', str(merged_ckpt_path),
    ]
    run_and_log(merge_cmd, merge_log, repo_root)
    print('[Pipeline] Merged checkpoint: {}'.format(merged_ckpt_path), flush=True)

    eval_cmd = [
        python_exec, '-u', 'main.py',
        '--dataset', 'CREMAD',
        '--gpu_ids', args.gpu_ids,
        '--fusion_method', 'concat',
        '--modulation', 'Ours',
        '--alpha', '0.8',
        '--random_seed', str(args.random_seed),
        '--ckpt_path', str(merged_ckpt_path),
        '--cremad_eval_sampling', 'uniform',
        '--cremad_eval_num_views', str(args.eval_num_views),
    ]
    run_and_log(eval_cmd, eval_log, repo_root)
    metrics = extract_final_accuracy(eval_log)

    summary = {
        'run_name': run_name,
        'base_log': str(base_log),
        'teacher_log': str(teacher_log),
        'merge_log': str(merge_log),
        'eval_log': str(eval_log),
        'base_ckpt': str(base_ckpt_path),
        'teacher_ckpt': str(teacher_export_path),
        'merged_ckpt': str(merged_ckpt_path),
        'metrics': metrics,
    }
    summary_path = run_dir / 'summary.json'
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    print('\n[Pipeline] Final metrics: Acc={acc:.4f}, Audio Acc={audio_acc:.4f}, Visual Acc={visual_acc:.4f}'.format(**metrics), flush=True)
    print('[Pipeline] Summary saved to {}'.format(summary_path), flush=True)


if __name__ == '__main__':
    main()

