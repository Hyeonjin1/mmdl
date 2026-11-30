"""Recompute follow-up results from condition JSONL checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEPLOYED = ROOT / 'team/experiments/nowait'
OLD = ROOT / 'historical'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run', type=Path)
parser.add_argument('--complete', action='store_true')
args = parser.parse_args()
config = json.loads((DEPLOYED / 'records/followup_config.json').read_text())
ids = config['targets']
assert len(set(ids)) == len(ids) == 40
targets = set(ids)


def records(path):
    if not path.exists():
        return {}
    result = {}
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b'\n') and not args.complete:
            break
        row = json.loads(line)
        qid = row['question_id']
        if qid in result:
            raise ValueError(f'Duplicate ID {qid} in {path}')
        result[qid] = row
    return result


def condition(directory, name, required):
    folder = directory / name
    gen = records(folder / 'generations.jsonl')
    judge = records(folder / 'judgments.jsonl')
    if not set(gen) <= targets or not set(judge) <= gen.keys() or required and set(gen) != targets:
        raise ValueError(f'Target set mismatch: {folder}')
    contracts = {r['contract'] for r in [*gen.values(), *judge.values()]}
    assert len(contracts) <= 1
    plan_path = directory / 'followup_config.json'
    if contracts and plan_path.exists():
        plan = json.loads(plan_path.read_text())
        digest = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        assert contracts == {digest}
    for row in gen.values():
        assert row['condition'] == name
        assert len(row['generated_token_ids']) == row['generated_tokens']
        assert row['generated_tokens'] == row['first_generated_tokens'] + row['answer_generated_tokens']
        if row['switched']:
            assert name == 'answer_switch' and row['first_generated_tokens'] == 4096
            assert 0 < row['answer_generated_tokens'] <= 128 and row['second_prompt_tokens'] > 0
        else:
            assert not row['answer_generated_tokens'] and not row['second_prompt_tokens']
    assert all(r['condition'] == name for r in judge.values())
    hits = {q for q,r in judge.items() if r['correct'] is True}
    pending = gen.keys() - judge.keys()
    failures = directory / 'judge_failures.jsonl'
    reasons = {}
    if failures.exists():
        for line in failures.read_text().splitlines():
            row = json.loads(line)
            if row['condition'] == name:
                reasons[row['question_id']] = row.get('judge_error')
    details = {q: dict(generated_tokens=r['generated_tokens'],
                       first_generated_tokens=r['first_generated_tokens'],
                       answer_generated_tokens=r['answer_generated_tokens'],
                       second_prompt_tokens=r['second_prompt_tokens'],
                       finish_reason=r['finish_reason'], switched=r['switched'],
                       correct=judge.get(q, {}).get('correct'),
                       prediction=judge.get(q, {}).get('prediction'),
                       pending_reason=reasons.get(q) if q in pending else None)
               for q, r in gen.items()}
    total = sum(r['generated_tokens'] for r in gen.values())
    old_b0_tokens = 8192 * len(gen)
    return dict(generated=len(gen), judged=len(judge), correct=len(hits), pending=len(pending),
                correct_ids=sorted(hits), pending_ids=sorted(pending),
                pending_reasons={q: reasons.get(q) for q in sorted(pending)}, per_item=details,
                missing_generation_ids=sorted(targets - gen.keys()),
                switched=sum(r['switched'] for r in gen.values()), generated_tokens=total,
                new_answer_tokens=sum(r['answer_generated_tokens'] for r in gen.values()),
                cue_tokens=sum(r['cue_tokens'] for r in gen.values()),
                second_prompt_tokens=sum(r['second_prompt_tokens'] for r in gen.values()),
                tokens_vs_b0=1-total/old_b0_tokens if old_b0_tokens else None,
                score_among_900=568+len(hits) if len(gen)==40 else None,
                last_generated_id=next(reversed(gen),None), last_judged_id=next(reversed(judge),None))


result = {}
for name in ('refined_mask', 'answer_switch'):
    old = condition(OLD, name, True)
    observed = condition(args.run, name, args.complete)
    if name == 'answer_switch':
        assert [old[k] for k in ('generated','judged','correct','pending','switched','generated_tokens')] == [40,39,19,1,29,143648]
    complete_generation = observed['generated'] == 40
    intersections = old['per_item'].keys() & observed['per_item'].keys()
    changed_tokens = [q for q in sorted(intersections) if old['per_item'][q]['generated_tokens'] != observed['per_item'][q]['generated_tokens']]
    changed_switch = [q for q in sorted(intersections) if old['per_item'][q]['switched'] != observed['per_item'][q]['switched']]
    result[name] = dict(historical=old, measured=observed, changed_token_ids=changed_tokens, changed_switch_ids=changed_switch,
                        gained_correct=sorted(set(observed['correct_ids'])-set(old['correct_ids'])) if complete_generation else None,
                        lost_correct=sorted(set(old['correct_ids'])-set(observed['correct_ids'])) if complete_generation else None,
                        pending_added=sorted(set(observed['pending_ids'])-set(old['pending_ids'])) if complete_generation else None,
                        pending_removed=sorted(set(old['pending_ids'])-set(observed['pending_ids'])) if complete_generation else None)
print(json.dumps(result, ensure_ascii=False, indent=2))
