import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/f508294bb8d5f662924bd9080759ffacf222c298.p', 'rb'))

# Sanitize arguments: convert numpy arrays to scalar values where needed
sanitized = {}
for key, value in data.items():
    if isinstance(value, np.ndarray):
        sanitized[key] = value.item() if value.size == 1 else float(value.flat[0])
    else:
        sanitized[key] = value

# Ensure rate is a valid scalar in [0, 1]
if 'rate' in sanitized:
    rate = float(sanitized['rate'])
    if not (0 <= rate <= 1):
        rate = min(max(rate, 0.0), 1.0)
    sanitized['rate'] = rate

tensorflow.keras.layers.Dropout(**sanitized)