"""Run COMET in the fsd-eval-comet venv (called by metric_ext/comet.py; never imported by fsd-enrich).

    python -m fsd_eval.metric_ext._comet_worker in.json out.json model.ckpt batch_size gpus(0|1)
in.json = [{"src", "mt", "ref"}, ...]; out.json = {"scores": [...], "system_score": float}.
"""
import json
import sys


def main():
    inp, out, ckpt, batch, gpus = sys.argv[1:6]
    from comet import load_from_checkpoint
    model = load_from_checkpoint(ckpt)
    data = json.load(open(inp, encoding='utf-8'))
    pred = model.predict(data, batch_size=int(batch), gpus=int(gpus), progress_bar=False, num_workers=1)
    json.dump(dict(scores=[float(x) for x in pred.scores], system_score=float(pred.system_score)),
              open(out, 'w', encoding='utf-8'))


if __name__ == '__main__':
    main()
