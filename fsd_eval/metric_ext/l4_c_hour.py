"""Lane L4 (group C) aggregator for form l4_c_hour (clock-hour directions).

l4_c_hour -> within_1h (share of all items within one hour, circular; failures wrong), front_back_acc (exact after
collapsing front-back mirror pairs; failures wrong), mean_err_deg (mean circular error in degrees, 30 per hour,
over parsed items only), n_parsed.
"""
from ..metrics import metric


@metric('l4_c_hour')
def l4_c_hour(items, results, **_):
    n = max(len(results), 1)
    parsed = [r for r in results if r['status'] != 'fail']
    return {'within_1h': sum(1 for r in parsed if r['value'] <= 1) / n,
            'front_back_acc': sum(1 for r in parsed if r['fb_ok']) / n,
            'mean_err_deg': 30.0 * sum(r['value'] for r in parsed) / len(parsed) if parsed else float('nan'),
            'n_parsed': len(parsed)}
