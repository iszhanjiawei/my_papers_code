"""Read-only check for the schedule, noise seeds, global advantages and saved policy."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

project=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project / "src"))
from aligndit.rl import reward_ablation
from aligndit.rl.mixed_speaker import SCHEDULE_HASHES

run = project / "runs/grpo_awm" / ("voxdub_150k_" + reward_ablation.ARM)
def read(p):
    return json.loads(p.read_bytes())
def seed_for(*args):
    raw=json.dumps(args,ensure_ascii=False,separators=(",",":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8],"little")%(2**63-1)
def check(step,ckpt=False):
    cfg=read(run/"run_config.json")
    assert (cfg["group"], cfg["batch_conditions"], cfg["mc"]) == (16, 8, 2)
    assert cfg["reward_order"] == ["text", "sync", "spk", "emo"]
    assert cfg["reward_ablation"] == reward_ablation.NAME
    assert tuple(cfg["weights"]) == reward_ablation.WEIGHTS
    assert cfg["normalization"] == reward_ablation.NORMALIZATION
    assert cfg["ctc_weight"] == 0
    assert cfg["global_candidates"] == 128 and cfg["policy_ranks"] == 2
    data=(run/'mixed_train.jsonl').read_bytes()
    assert hashlib.sha256(data).hexdigest()==cfg['pair_manifest_sha256']==SCHEDULE_HASHES[cfg['steps']]
    assert 1 <= step <= cfg["steps"] and len(data.splitlines()) == 8 * cfg["steps"]
    rows=list(map(json.loads,data.splitlines()[(step-1)*8:step*8]))
    log=read(run/f'train/step_{step:06}.json')
    groups=log['groups']
    assert len(groups)==8 and len({r['target_key'] for r in groups})==8
    for name in ['short','standard']:
        for flag in (False,True):
            assert sum(r['ref_regime']==name and r['target_key'].startswith('speakervid/')==flag for r in groups)==2
    for row,g in zip(rows,groups,strict=True):
        for key in ('reference_key','target_key','ref_regime','protocol'):
            assert g[key]==row[key]
        assert [c['candidate'] for c in g['candidates']]==list(range(16))
        assert len(set(c['wer']['words'] for c in g['candidates']))==1
        for j,c in enumerate(g['candidates']):
            assert c['seed']==seed_for(cfg['seed'],'train',step,g['target_key'],j)
            if not c['silent']:
                assert abs(1-c['wer']['edits']/c['wer']['words']-c['reward']['text'])<1e-7
    assert all(len(g["candidates"]) == 16 for g in groups)
    seeds={c['seed'] for g in groups for c in g['candidates']}
    assert len(seeds)==128
    m=np.asarray([[[c['reward'][k] for k in cfg['reward_order']] for c in g['candidates']] for g in groups])
    assert m.shape==(8,16,4) and np.isfinite(m).all()
    if cfg["normalization"] == "batch":
        sigma = m.std((0, 1))
        m = np.divide(m, sigma, where=sigma > 1.e-6, out=np.zeros_like(m))
    elif cfg["normalization"] != "raw":
        raise ValueError(cfg["normalization"])
    f = (m * cfg["weights"]).sum(2)
    d=f.std(1,keepdims=True)
    adv=np.divide(f-f.mean(1,keepdims=True),d,where=d>1.e-6,out=np.zeros_like(f))
    measured=np.asarray([[c['advantage'] for c in g['candidates']] for g in groups])
    diff=np.max(np.abs(adv-measured))
    assert diff<1e-9
    stats=log['stats']
    assert stats['ranks_synced']==1 and stats['global_candidates']==128 and stats['backward_calls_per_rank']==64
    assert stats['gradient_norm']>0 and np.isfinite(list(log['loss'].values())).all()
    print(f"step {step}: 8 x 16 verified. Distinct seeds={len(seeds)}, silent={sum(c['silent'] for g in groups for c in g['candidates'])}, max advantage difference={diff:.2g}, active={stats['active_groups']}, grad={stats['gradient_norm']:.6f}, seconds={stats['step_seconds']:.2f}")
    if ckpt:
        import torch
        folder=run/'checkpoints'
        final=folder/f"model_{150000+cfg['steps']}.pt"
        if cfg["steps"] == 500 and step == 500:
            assert list(folder.glob("*.pt")) == [final]
        obj=torch.load(final if final.exists() else folder/'model_last.pt',map_location='cpu',mmap=True,weights_only=True)
        k=int(obj['ema_model_state_dict']['step'])
        assert obj['update']==150000+k and step <= k <= cfg["steps"] and obj['ema_model_state_dict']['initted']
        opt=obj['optimizer_state_dict']['state']
        assert len(opt)>0 and {int(v['step']) for v in opt.values()}=={k}
        print(f"Verified checkpoint update={obj['update']}, EMA steps={k}, optimizer state tensors={len(opt)}")
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',type=int)
    p.add_argument('--checkpoint',action='store_true')
    p.add_argument('--steps', type=int, choices=tuple(SCHEDULE_HASHES), default=1000)
    opts=p.parse_args()
    if opts.steps == 500:
        run=run.with_name(run.name+"_500")
    check(opts.step,opts.checkpoint)
