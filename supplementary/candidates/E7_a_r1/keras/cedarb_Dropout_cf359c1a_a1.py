```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cf359c1a7efd7a028763cbe45549ecfb4d362df7.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        arr = np.asarray(rate, dtype=float).reshape(-1)
        rate = float(arr[0]) if arr.size > 0 else 0.0
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.0
    if not np.isfinite(rate):
        rate = 0.0
    rate = min(max(rate, 0