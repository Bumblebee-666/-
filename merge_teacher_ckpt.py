import argparse
import copy
import os

import torch


def parse_args():
    parser = argparse.ArgumentParser(description='Merge unimodal teacher branches back into a fused checkpoint.')
    parser.add_argument('--base_ckpt', required=True, type=str,
                        help='Base fused checkpoint that keeps the fused decision behavior.')
    parser.add_argument('--output_ckpt', required=True, type=str,
                        help='Path to save the merged checkpoint.')
    parser.add_argument('--audio_teacher_ckpt', default='', type=str,
                        help='Optional audio teacher checkpoint to graft into the base model.')
    parser.add_argument('--visual_teacher_ckpt', default='', type=str,
                        help='Optional visual teacher checkpoint to graft into the base model.')
    parser.add_argument('--audio_scope', default='all', choices=['heads', 'layer4', 'all'],
                        help='How much of the audio branch to copy from the audio teacher.')
    parser.add_argument('--visual_scope', default='all', choices=['heads', 'layer4', 'all'],
                        help='How much of the visual branch to copy from the visual teacher.')
    parser.add_argument('--copy_fused_bias', action='store_true',
                        help='Also copy the fused classifier bias from the available teacher checkpoint(s).')
    return parser.parse_args()


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu')
    state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    return checkpoint, state_dict


def resolve_key(state_dict, raw_key):
    candidates = [f'module.{raw_key}', raw_key]
    for candidate in candidates:
        if candidate in state_dict:
            return candidate
    raise KeyError(f'Key not found: {raw_key}')


def resolve_prefix(state_dict, raw_prefix):
    candidates = [f'module.{raw_prefix}', raw_prefix]
    for candidate in candidates:
        if any(key.startswith(candidate) for key in state_dict.keys()):
            return candidate
    return None


def copy_prefix(dst_state, src_state, raw_prefix):
    prefix_dst = resolve_prefix(dst_state, raw_prefix)
    prefix_src = resolve_prefix(src_state, raw_prefix)
    if prefix_dst is None or prefix_src is None:
        return 0

    copied = 0
    for key in list(dst_state.keys()):
        if key.startswith(prefix_dst):
            suffix = key[len(prefix_dst):]
            src_key = prefix_src + suffix
            if src_key not in src_state:
                continue
            dst_state[key] = src_state[src_key].clone()
            copied += 1
    return copied

def copy_branch(dst_state, src_state, modality, scope):
    if modality == 'audio':
        raw_prefixes = ['head_audio.', 'boost_head_audio.']
        if scope == 'layer4':
            raw_prefixes.insert(0, 'audio_net.layer4.')
        elif scope == 'all':
            raw_prefixes.insert(0, 'audio_net.')
    elif modality == 'visual':
        raw_prefixes = ['head_video.', 'boost_head_video.']
        if scope == 'layer4':
            raw_prefixes.insert(0, 'visual_net.layer4.')
        elif scope == 'all':
            raw_prefixes.insert(0, 'visual_net.')
    else:
        raise ValueError(f'Unsupported modality: {modality}')

    copied = {}
    for raw_prefix in raw_prefixes:
        copied[raw_prefix] = copy_prefix(dst_state, src_state, raw_prefix)
    return copied


def copy_fused_head_slice(dst_state, src_state, modality):
    dst_key = resolve_key(dst_state, 'head.weight')
    src_key = resolve_key(src_state, 'head.weight')
    split = dst_state[dst_key].shape[1] // 2
    if modality == 'audio':
        dst_state[dst_key][:, :split] = src_state[src_key][:, :split].clone()
    elif modality == 'visual':
        dst_state[dst_key][:, split:] = src_state[src_key][:, split:].clone()
    else:
        raise ValueError(f'Unsupported modality: {modality}')


def maybe_copy_fused_bias(dst_state, source_states):
    if not source_states:
        return False
    dst_key = resolve_key(dst_state, 'head.bias')
    source_biases = []
    for state in source_states:
        src_key = resolve_key(state, 'head.bias')
        source_biases.append(state[src_key].clone())
    dst_state[dst_key] = torch.stack(source_biases, dim=0).mean(dim=0)
    return True


def build_output_checkpoint(base_checkpoint, merged_state, merge_info):
    if isinstance(base_checkpoint, dict):
        output = copy.deepcopy(base_checkpoint)
        output['model'] = merged_state
        output['merge_info'] = merge_info
        return output
    return merged_state


def main():
    args = parse_args()

    if not args.audio_teacher_ckpt and not args.visual_teacher_ckpt:
        raise ValueError('At least one of --audio_teacher_ckpt or --visual_teacher_ckpt must be provided.')

    base_checkpoint, merged_state = load_checkpoint(args.base_ckpt)
    merged_state = copy.deepcopy(merged_state)

    merge_info = {
        'base_ckpt': args.base_ckpt,
        'audio_teacher_ckpt': args.audio_teacher_ckpt,
        'visual_teacher_ckpt': args.visual_teacher_ckpt,
        'audio_scope': args.audio_scope,
        'visual_scope': args.visual_scope,
        'copy_fused_bias': bool(args.copy_fused_bias),
        'copied_prefixes': {},
    }

    bias_sources = []
    if args.audio_teacher_ckpt:
        _, audio_state = load_checkpoint(args.audio_teacher_ckpt)
        merge_info['copied_prefixes']['audio'] = copy_branch(merged_state, audio_state, modality='audio', scope=args.audio_scope)
        copy_fused_head_slice(merged_state, audio_state, modality='audio')
        bias_sources.append(audio_state)

    if args.visual_teacher_ckpt:
        _, visual_state = load_checkpoint(args.visual_teacher_ckpt)
        merge_info['copied_prefixes']['visual'] = copy_branch(merged_state, visual_state, modality='visual', scope=args.visual_scope)
        copy_fused_head_slice(merged_state, visual_state, modality='visual')
        bias_sources.append(visual_state)

    if args.copy_fused_bias:
        maybe_copy_fused_bias(merged_state, bias_sources)

    output = build_output_checkpoint(base_checkpoint, merged_state, merge_info)
    output_dir = os.path.dirname(args.output_ckpt)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(output, args.output_ckpt)

    print('Merged checkpoint saved to {}'.format(args.output_ckpt))
    for modality, copied in merge_info['copied_prefixes'].items():
        copied_str = ', '.join('{}={}'.format(prefix, count) for prefix, count in copied.items())
        print('[{}] {}'.format(modality, copied_str))


if __name__ == '__main__':
    main()

