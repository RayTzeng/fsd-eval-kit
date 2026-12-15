"""Extra per-item forms, one module per lane (e.g. l4_temporal.py), auto-imported.
Register with `from ..core import form, result, fail`. Pure Python only (stdlib + regex), and every form
needs a JavaScript twin in fsd_eval/web/forms_<same name>.js that passes tools/parity.py."""
import importlib
import os

for _f in sorted(os.listdir(os.path.dirname(os.path.abspath(__file__)))):
    if _f.endswith('.py') and not _f.startswith('_'):
        importlib.import_module(__name__ + '.' + _f[:-3])
