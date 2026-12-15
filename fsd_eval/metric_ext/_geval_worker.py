"""Local G-Eval judge worker (called by metric_ext/geval.py; never imported by metrics.py). Standalone: it imports
only torch / transformers, so it can be copied to a shared folder and run on another host too.

    python _geval_worker.py in.json out.jsonl
in.json  = {"model_dir": <local snapshot dir>, "max_new_tokens": 8, "device": "cuda"|"cpu",
            "requests": [{"k": <cache key>, "prompt": <full G-Eval prompt>}, ...]}
out.jsonl: one line per request, written as it is judged (a crash keeps the finished ones):
  {"k", "reply": greedy text, "digit_step": index of the first generated token that is one of "1".."5" (or null),
   "probs": [p(1)..p(5)] at that step, renormalised over the five digits (or null),
   "digit_mass": the five digits' share of the full softmax at that step (or null)}

Decoding: the prompt is the single user turn of the model's chat template with thinking disabled
(enable_thinking=False), batch size 1, greedy (do_sample=False; temperature / top-p / top-k unset), so a re-run on the
same hardware and library versions gives the same judgments. GPUs: whatever CUDA_VISIBLE_DEVICES shows, layers spread
with device_map="auto"; bf16 weights.
"""
import json
import sys


def main():
    inp, outp = sys.argv[1:3]
    cfg = json.load(open(inp, encoding='utf-8'))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(cfg['model_dir'])
    kw = dict(dtype=torch.bfloat16)
    if cfg.get('device', 'cuda') == 'cuda':
        kw['device_map'] = 'auto'
    model, info = AutoModelForCausalLM.from_pretrained(cfg['model_dir'], output_loading_info=True, **kw)
    model.eval()
    if info.get('missing_keys'):   # the text-only class must find every language-model weight in the checkpoint
        raise RuntimeError('judge weights missing: %s' % sorted(info['missing_keys'])[:10])
    print('[geval worker] loaded %s on %s; unused checkpoint keys: %d' % (cfg['model_dir'], cfg.get('device'),
          len(info.get('unexpected_keys') or [])), file=sys.stderr, flush=True)
    dev = next(model.parameters()).device
    digit_ids = []
    for d in '12345':
        ids = tok.encode(d, add_special_tokens=False)
        assert len(ids) == 1, (d, ids)
        digit_ids.append(ids[0])
    with open(outp, 'a', encoding='utf-8') as fh:
        for rq in cfg['requests']:
            text = tok.apply_chat_template([dict(role='user', content=rq['prompt'])], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            enc = tok(text, return_tensors='pt', add_special_tokens=False).to(dev)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=int(cfg.get('max_new_tokens', 8)), do_sample=False,
                                   temperature=None, top_p=None, top_k=None, output_logits=True,
                                   return_dict_in_generate=True, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            new = g.sequences[0, enc['input_ids'].shape[1]:].tolist()
            rec = dict(k=rq['k'], reply=tok.decode(new, skip_special_tokens=True), digit_step=None, probs=None,
                       digit_mass=None)
            for s, t in enumerate(new):
                if t in digit_ids:
                    p = torch.softmax(g.logits[s][0].float(), dim=-1)
                    pd = p[digit_ids]
                    rec.update(digit_step=s, digit_mass=float(pd.sum()), probs=[float(x) for x in (pd / pd.sum())])
                    break
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()


if __name__ == '__main__':
    main()
