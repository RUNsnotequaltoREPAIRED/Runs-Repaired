import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/dcb2da61b0dc29154127121915446469f0ff60c5.p', 'rb'))

# Sanitize arguments: reduce any array/list values to scalar values,
# since SpatialDropout1D(rate, seed, name, dtype) only accepts scalars.
for key, value in list(data.items()):
    if isinstance(value, np.ndarray):
        flat = np.ravel(value)
        data[key] = flat[0].item() if flat.size else None
    elif isinstance(value, (list, tuple)) and len(value) > 0:
        data[key] = value[0]

# Ensure rate is a scalar float within the valid range [0, 1]
if 'rate' in data and data['rate'] is not None:
    data['rate'] = float(min(max(float(data['rate']), 0.0), 1.0))

tensorflow.keras.layers.SpatialDropout1D(**data)