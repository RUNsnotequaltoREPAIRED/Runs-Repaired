import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/15f6910860fdf59aaa210b0d24d1f579b8202a32.p', 'rb'))


def _to_scalar(value):
    if isinstance(value, np.ndarray):
        flat = value.ravel()
        return flat[0].item() if flat.size > 0 else 0.0
    if isinstance(value, (list, tuple)):
        return value[0] if len(value) > 0 else 0.0
    return value


if 'rate' in data:
    rate = _to_scalar(data['rate'])
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.0
    rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

for key, value in list(data.items()):
    if key == 'rate':
        continue
    if isinstance(value, np.ndarray):
        data[key] = _to_scalar(value)
    elif isinstance(value, (list, tuple)) and key in ('seed',):
        data[key] = _to_scalar(value)

tensorflow.keras.layers.Dropout(**data)