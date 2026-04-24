#!/usr/bin/env python3
"""Normalize AMC/AIME to MATH's {problem, answer} schema."""
import json, os

src_dir = '/data/chenhongrui/dual-grpo/marti_base/data'
out_dir = '/data/chenhongrui/dual-grpo/data'

# AMC has 'problem'+'answer' already, but strip extras for a clean subset.
# AIME uses 'prompt'+'answer' — rename to 'problem'.
for ds, prompt_key in [('AMC', 'problem'), ('AIME', 'prompt')]:
    for split in ['train', 'test']:
        src = f'{src_dir}/{ds}/{split}.jsonl'
        dst = f'{out_dir}/{ds.lower()}_{split}.jsonl'
        if not os.path.exists(src): continue
        with open(src) as f, open(dst, 'w') as g:
            for line in f:
                d = json.loads(line)
                g.write(json.dumps({'problem': d[prompt_key], 'answer': str(d['answer'])}) + '\n')
        n = sum(1 for _ in open(dst))
        print(f'{dst}: {n} lines')

# Verify schema
print('\n-- sample amc_train ---')
d = json.loads(open(f'{out_dir}/amc_train.jsonl').readline())
print(d['problem'][:100])
print('answer:', d['answer'])
print('-- sample aime_test ---')
d = json.loads(open(f'{out_dir}/aime_test.jsonl').readline())
print(d['problem'][:100])
print('answer:', d['answer'])
