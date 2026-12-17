"""Offline sensitivity check. Never change the arithmetic or overwrite pilot decisions."""
import csv
import json
import statistics
import sys
from pathlib import Path

from pilot_luna import check, Tokenizer
from law_refinement.training.post_training.revisions import restore_spacing
from law_refinement.training.post_training.teacher import number


def review(folder):
    rows = list(map(json.loads, (folder/'drafts.jsonl').read_text().splitlines()))
    events = list(map(json.loads, (folder/'outcomes.jsonl').read_text().splitlines()))
    tok = Tokenizer.from_file(str(folder/'tokenizer.json'))
    last = {e['index']: e for e in events}
    assert len(last) == len(rows) == 200
    for event in events:
        score = check(rows[event['index']], event['reply'], tok)
        assert score['reason'] == event['reason']
    output = []
    for i, row in enumerate(rows):
        e = last[i]
        rec = dict(index=i, nfe=row['n'], step=row['m'], attempts=e['attempt'],
                   reason=e['reason'], edit_distance=e.get('distance'), restored=None)
        if 'distance' in e:
            draft = row['draft']
            alt = restore_spacing(draft, e['code'])
            assert number(alt,repair=True) == e['value']
            from law_refinement.training.post_training.revisions import token_edits
            a = tok.encode(alt,add_special_tokens=False).ids
            b = tok.encode(draft,add_special_tokens=False).ids
            assert tok.decode(a,skip_special_tokens=False)==alt and len(a)+row['prefix']+1<=512
            rec['restored'] = min(e['distance'],token_edits(a,b))
        output.append(rec)
    with (folder/'audit.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    for field in ('edit_distance','restored'):
        for include in (False,True):
            ds=[r[field] for r in output if r[field] is not None and r[field]<=24
                and (include or r['reason']!='answer_literal')]
            print(field, 'include flagged',include,'n',len(ds),'median',statistics.median(ds),
                  'within5',sum(d<=5 for d in ds))
    print('Only spacing improved',sum(r['restored']<r['edit_distance'] for r in output if r['restored'] is not None))
    print('USD',sum(e['usd'] for e in events))


if __name__=='__main__':
    review(Path(sys.argv[1]))
