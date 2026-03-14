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
    parser = argparse.ArgumentParser(
        description='Run the full KineticSound audio-teacher -> visual-teacher -> joint-refine pipeline with one command.'
    )
    parser.add_argument('--gpu_ids', default='0,1,2', type=str,
                        help='GPU ids used by the pipeline. "0,1,2" runs audio/visual teachers on the first two GPUs and joint refine on the third.')
    parser.add_argument('--python_exec', default=sys.executable, type=str,
                        help='Python executable used for subprocess calls.')
    parser.add_argument('--random_seed', default=0, type=int,
                        help='Random seed shared across all stages.')
    parser.add_argument('--base_ckpt',
                        default='ckpt/best_model_of_dataset_KineticSound_Ours_alpha_0.8_optimizer_sgd_training_epochs_0_epoch_49_acc_0.7300970873786408.pth',
                        type=str,
                        help='Strong fused checkpoint used as the stage-2 starting point.')
    parser.add_argument('--audio_epochs', default=18, type=int,
                        help='Epochs for the audio-teacher stage.')
    parser.add_argument('--visual_epochs', default=18, type=int,
                        help='Epochs for the visual-teacher stage.')
    parser.add_argument('--joint_epochs', default=18, type=int,
                        help='Epochs for the final joint-repair stage.')
    parser.add_argument('--joint_unfreeze_scope', default='layer3_layer4', type=str,
                        choices=['layer4', 'layer3_layer4', 'all_target'],
                        help='Backbone scope used by the final joint-repair stage.')
    parser.add_argument('--log_root', default='logs', type=str,
                        help='Directory where pipeline logs and summary are stored.')
    parser.add_argument('--run_name', default='', type=str,
                        help='Optional run name. Defaults to a timestamped KineticSound pipeline folder.')
    parser.add_argument('--pipeline_profile', default='v9_fixed_frames', type=str,
                        choices=['v9_fixed_frames', 'v10_visual_push'],
                        help='Preset stage-2 recipe used by the one-click KineticSound pipeline.')
    return parser.parse_args()


def quote_command(cmd):
    return ' '.join(shlex.quote(str(part)) for part in cmd)


def resolve_pipeline_gpus(raw_gpu_ids):
    gpu_ids = []
    for token in str(raw_gpu_ids).replace(',', ' ').split():
        cleaned = token.strip()
        if cleaned:
            gpu_ids.append(cleaned)
    if not gpu_ids:
        gpu_ids = ['0']
    if len(gpu_ids) == 1:
        return gpu_ids[0], gpu_ids[0], gpu_ids[0]
    if len(gpu_ids) == 2:
        return gpu_ids[0], gpu_ids[1], gpu_ids[0]
    return gpu_ids[0], gpu_ids[1], gpu_ids[2]


def get_pipeline_profile(profile_name):
    profiles = {
        'v9_fixed_frames': {
            'audio': {
                'unfreeze_scope': 'layer3_layer4',
                'lr': '0.00006',
                'lr_decay_step': '8',
                'lr_decay_ratio': '0.5',
                'audio_ce_weight': '1.30',
                'audio_specialist_ce_weight': '0.40',
                'kd_weight': '0.04',
                'fused_consistency_weight': '0.15',
                'temperature': '2.0',
                'eval_audio_blend': '0.0',
            },
            'visual': {
                'unfreeze_scope': 'layer3_layer4',
                'lr': '0.00006',
                'lr_decay_step': '8',
                'lr_decay_ratio': '0.5',
                'visual_ce_weight': '1.35',
                'specialist_ce_weight': '0.50',
                'kd_weight': '0.04',
                'fused_consistency_weight': '0.15',
                'temperature': '2.0',
                'eval_visual_blend': '0.0',
            },
            'joint': {
                'lr': '0.00005',
                'lr_decay_step': '7',
                'lr_decay_ratio': '0.5',
                'audio_ce_weight': '1.18',
                'visual_ce_weight': '1.28',
                'audio_specialist_ce_weight': '0.22',
                'specialist_ce_weight': '0.28',
                'kd_weight': '0.08',
                'fused_consistency_weight': '0.22',
                'temperature': '2.0',
                'repair_margin': '0.008',
                'repair_gain': '6.5',
                'repair_cap': '2.4',
                'consistency_floor': '0.30',
                'save_metric': 'sum_unimodal',
                'acc_drop_tolerance': '0.020',
                'eval_audio_blend': '0.0',
                'eval_visual_blend': '0.0',
            },
            'final_eval': {
                'audio_blend': '0.0',
                'visual_blend': '0.0',
            },
        },
        'v10_visual_push': {
            'audio': {
                'unfreeze_scope': 'layer3_layer4',
                'lr': '0.00006',
                'lr_decay_step': '8',
                'lr_decay_ratio': '0.5',
                'audio_ce_weight': '1.30',
                'audio_specialist_ce_weight': '0.40',
                'kd_weight': '0.04',
                'fused_consistency_weight': '0.15',
                'temperature': '2.0',
                'eval_audio_blend': '0.05',
            },
            'visual': {
                'unfreeze_scope': 'all_target',
                'lr': '0.00005',
                'lr_decay_step': '10',
                'lr_decay_ratio': '0.5',
                'visual_ce_weight': '1.55',
                'specialist_ce_weight': '0.60',
                'kd_weight': '0.03',
                'fused_consistency_weight': '0.08',
                'temperature': '2.0',
                'eval_visual_blend': '0.0',
            },
            'joint': {
                'lr': '0.00004',
                'lr_decay_step': '8',
                'lr_decay_ratio': '0.5',
                'audio_ce_weight': '1.10',
                'visual_ce_weight': '1.40',
                'audio_specialist_ce_weight': '0.18',
                'specialist_ce_weight': '0.36',
                'kd_weight': '0.07',
                'fused_consistency_weight': '0.16',
                'temperature': '2.0',
                'repair_margin': '0.006',
                'repair_gain': '7.2',
                'repair_cap': '2.8',
                'consistency_floor': '0.22',
                'save_metric': 'sum_unimodal',
                'acc_drop_tolerance': '0.020',
                'eval_audio_blend': '0.05',
                'eval_visual_blend': '0.0',
            },
            'final_eval': {
                'audio_blend': '0.05',
                'visual_blend': '0.0',
            },
        },
    }
    return profiles[profile_name]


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


def extract_best_stage2_ckpt(log_path, repo_root):
    pattern = re.compile(r'The best model has been saved at\s+(.+?\.pth)\.?')
    last_match = None
    for line in log_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        match = pattern.search(line)
        if match:
            last_match = match.group(1).strip()
    if last_match is None:
        raise RuntimeError('Could not find a saved stage2 checkpoint path in {}'.format(log_path))
    checkpoint_path = Path(last_match)
    if not checkpoint_path.is_absolute():
        checkpoint_path = (repo_root / checkpoint_path).resolve()
    return checkpoint_path


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    run_name = args.run_name or 'ks_pipeline_{}'.format(datetime.now().strftime('%Y%m%d_%H%M%S'))
    run_dir = (repo_root / args.log_root / run_name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    profile = get_pipeline_profile(args.pipeline_profile)

    python_exec = args.python_exec
    audio_gpu, visual_gpu, joint_gpu = resolve_pipeline_gpus(args.gpu_ids)

    base_ckpt_path = Path(args.base_ckpt)
    if not base_ckpt_path.is_absolute():
        base_ckpt_path = (repo_root / base_ckpt_path).resolve()
    if not base_ckpt_path.exists():
        fallback_ckpt = (repo_root / 'ckpt' / 'ks_triplet_v7_joint_best.pth').resolve()
        if fallback_ckpt.exists():
            print('[Pipeline] Base checkpoint not found, fallback to {}'.format(fallback_ckpt), flush=True)
            base_ckpt_path = fallback_ckpt
        else:
            raise FileNotFoundError('Base checkpoint not found: {}'.format(base_ckpt_path))

    audio_log = run_dir / '01_audio_teacher.log'
    visual_log = run_dir / '02_visual_teacher.log'
    merge_log = run_dir / '02_5_merge_init.log'
    joint_log = run_dir / '03_joint_refine.log'
    eval_log = run_dir / '04_final_eval.log'

    audio_teacher_ckpt = (repo_root / 'ckpt' / '{}_audio_teacher_best.pth'.format(run_name)).resolve()
    visual_teacher_ckpt = (repo_root / 'ckpt' / '{}_visual_teacher_best.pth'.format(run_name)).resolve()
    merged_init_ckpt = (repo_root / 'ckpt' / '{}_merged_init.pth'.format(run_name)).resolve()
    final_export_ckpt = (repo_root / 'ckpt' / '{}_joint_best.pth'.format(run_name)).resolve()

    audio_cfg = profile['audio']
    audio_cmd = [
        python_exec, '-u', 'main.py',
        '--dataset', 'KineticSound',
        '--train',
        '--stage2_tune',
        '--gpu_ids', audio_gpu,
        '--fusion_method', 'concat',
        '--modulation', 'Ours',
        '--batch_size', '64',
        '--optimizer', 'sgd',
        '--alpha', '0.8',
        '--random_seed', str(args.random_seed),
        '--input_mask_mode', 'audio_only',
        '--stage2_init_ckpt', str(base_ckpt_path),
        '--stage2_target', 'audio',
        '--stage2_unfreeze_scope', audio_cfg['unfreeze_scope'],
        '--stage2_epochs', str(args.audio_epochs),
        '--stage2_lr', audio_cfg['lr'],
        '--stage2_lr_decay_step', audio_cfg['lr_decay_step'],
        '--stage2_lr_decay_ratio', audio_cfg['lr_decay_ratio'],
        '--stage2_audio_ce_weight', audio_cfg['audio_ce_weight'],
        '--stage2_audio_specialist_ce_weight', audio_cfg['audio_specialist_ce_weight'],
        '--stage2_kd_weight', audio_cfg['kd_weight'],
        '--stage2_fused_consistency_weight', audio_cfg['fused_consistency_weight'],
        '--stage2_temperature', audio_cfg['temperature'],
        '--stage2_eval_audio_blend', audio_cfg['eval_audio_blend'],
        '--stage2_tune_shared_head',
        '--stage2_train_bias',
        '--stage2_save_metric', 'audio',
        '--stage2_acc_drop_tolerance', '-1',
        '--stage2_export_path', str(audio_teacher_ckpt),
    ]
    run_and_log(audio_cmd, audio_log, repo_root)
    print('[Pipeline] Audio teacher checkpoint: {}'.format(audio_teacher_ckpt), flush=True)

    visual_cfg = profile['visual']
    visual_cmd = [
        python_exec, '-u', 'main.py',
        '--dataset', 'KineticSound',
        '--train',
        '--stage2_tune',
        '--gpu_ids', visual_gpu,
        '--fusion_method', 'concat',
        '--modulation', 'Ours',
        '--batch_size', '64',
        '--optimizer', 'sgd',
        '--alpha', '0.8',
        '--random_seed', str(args.random_seed),
        '--input_mask_mode', 'visual_only',
        '--stage2_init_ckpt', str(base_ckpt_path),
        '--stage2_target', 'visual',
        '--stage2_unfreeze_scope', visual_cfg['unfreeze_scope'],
        '--stage2_epochs', str(args.visual_epochs),
        '--stage2_lr', visual_cfg['lr'],
        '--stage2_lr_decay_step', visual_cfg['lr_decay_step'],
        '--stage2_lr_decay_ratio', visual_cfg['lr_decay_ratio'],
        '--stage2_visual_ce_weight', visual_cfg['visual_ce_weight'],
        '--stage2_specialist_ce_weight', visual_cfg['specialist_ce_weight'],
        '--stage2_kd_weight', visual_cfg['kd_weight'],
        '--stage2_fused_consistency_weight', visual_cfg['fused_consistency_weight'],
        '--stage2_temperature', visual_cfg['temperature'],
        '--stage2_eval_visual_blend', visual_cfg['eval_visual_blend'],
        '--stage2_tune_shared_head',
        '--stage2_train_bias',
        '--stage2_save_metric', 'visual',
        '--stage2_acc_drop_tolerance', '-1',
        '--stage2_export_path', str(visual_teacher_ckpt),
    ]
    run_and_log(visual_cmd, visual_log, repo_root)
    print('[Pipeline] Visual teacher checkpoint: {}'.format(visual_teacher_ckpt), flush=True)

    merge_cmd = [
        python_exec, 'merge_teacher_ckpt.py',
        '--base_ckpt', str(base_ckpt_path),
        '--audio_teacher_ckpt', str(audio_teacher_ckpt),
        '--visual_teacher_ckpt', str(visual_teacher_ckpt),
        '--audio_scope', 'all',
        '--visual_scope', 'all',
        '--copy_fused_bias',
        '--output_ckpt', str(merged_init_ckpt),
    ]
    run_and_log(merge_cmd, merge_log, repo_root)
    print('[Pipeline] Merged joint init checkpoint: {}'.format(merged_init_ckpt), flush=True)

    joint_cmd = [
        python_exec, '-u', 'main.py',
        '--dataset', 'KineticSound',
        '--train',
        '--stage2_tune',
        '--gpu_ids', joint_gpu,
        '--fusion_method', 'concat',
        '--modulation', 'Ours',
        '--batch_size', '64',
        '--optimizer', 'sgd',
        '--alpha', '0.8',
        '--random_seed', str(args.random_seed),
        '--stage2_init_ckpt', str(merged_init_ckpt),
        '--stage2_audio_teacher_ckpt', str(audio_teacher_ckpt),
        '--stage2_visual_teacher_ckpt', str(visual_teacher_ckpt),
        '--stage2_target', 'both',
        '--stage2_unfreeze_scope', str(args.joint_unfreeze_scope),
        '--stage2_epochs', str(args.joint_epochs),
        '--stage2_lr', profile['joint']['lr'],
        '--stage2_lr_decay_step', profile['joint']['lr_decay_step'],
        '--stage2_lr_decay_ratio', profile['joint']['lr_decay_ratio'],
        '--stage2_audio_ce_weight', profile['joint']['audio_ce_weight'],
        '--stage2_visual_ce_weight', profile['joint']['visual_ce_weight'],
        '--stage2_audio_specialist_ce_weight', profile['joint']['audio_specialist_ce_weight'],
        '--stage2_specialist_ce_weight', profile['joint']['specialist_ce_weight'],
        '--stage2_kd_weight', profile['joint']['kd_weight'],
        '--stage2_fused_consistency_weight', profile['joint']['fused_consistency_weight'],
        '--stage2_temperature', profile['joint']['temperature'],
        '--stage2_tune_shared_head',
        '--stage2_adaptive_repair',
        '--stage2_repair_margin', profile['joint']['repair_margin'],
        '--stage2_repair_gain', profile['joint']['repair_gain'],
        '--stage2_repair_cap', profile['joint']['repair_cap'],
        '--stage2_consistency_floor', profile['joint']['consistency_floor'],
        '--stage2_save_metric', profile['joint']['save_metric'],
        '--stage2_acc_drop_tolerance', profile['joint']['acc_drop_tolerance'],
        '--stage2_eval_audio_blend', profile['joint']['eval_audio_blend'],
        '--stage2_eval_visual_blend', profile['joint']['eval_visual_blend'],
        '--stage2_export_path', str(final_export_ckpt),
        '--use_author_targets',
        '--save_goal_ckpt',
        '--goal_ckpt_tag', '{}_goal'.format(run_name),
    ]
    run_and_log(joint_cmd, joint_log, repo_root)
    best_stage2_ckpt = extract_best_stage2_ckpt(joint_log, repo_root)
    print('[Pipeline] Joint-repair best checkpoint: {}'.format(best_stage2_ckpt), flush=True)
    print('[Pipeline] Joint-repair export checkpoint: {}'.format(final_export_ckpt), flush=True)

    eval_cmd = [
        python_exec, '-u', 'main.py',
        '--dataset', 'KineticSound',
        '--gpu_ids', joint_gpu,
        '--fusion_method', 'concat',
        '--modulation', 'Ours',
        '--alpha', '0.8',
        '--random_seed', str(args.random_seed),
        '--ckpt_path', str(final_export_ckpt),
        '--stage2_eval_audio_blend', profile['final_eval']['audio_blend'],
        '--stage2_eval_visual_blend', profile['final_eval']['visual_blend'],
        '--use_author_targets',
    ]
    run_and_log(eval_cmd, eval_log, repo_root)
    metrics = extract_final_accuracy(eval_log)

    summary = {
        'run_name': run_name,
        'audio_log': str(audio_log),
        'visual_log': str(visual_log),
        'merge_log': str(merge_log),
        'joint_log': str(joint_log),
        'eval_log': str(eval_log),
        'base_ckpt': str(base_ckpt_path),
        'audio_teacher_ckpt': str(audio_teacher_ckpt),
        'visual_teacher_ckpt': str(visual_teacher_ckpt),
        'merged_init_ckpt': str(merged_init_ckpt),
        'joint_export_ckpt': str(final_export_ckpt),
        'joint_best_ckpt': str(best_stage2_ckpt),
        'metrics': metrics,
        'pipeline_profile': args.pipeline_profile,
        'gpus': {
            'audio_teacher': audio_gpu,
            'visual_teacher': visual_gpu,
            'joint_refine': joint_gpu,
        },
    }
    summary_path = run_dir / 'summary.json'
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    print('\n[Pipeline] Final metrics: Acc={acc:.4f}, Audio Acc={audio_acc:.4f}, Visual Acc={visual_acc:.4f}'.format(**metrics), flush=True)
    print('[Pipeline] Summary saved to {}'.format(summary_path), flush=True)


if __name__ == '__main__':
    main()
