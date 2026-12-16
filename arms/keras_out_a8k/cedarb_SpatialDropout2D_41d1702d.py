import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/41d1702da69f909ce8d3a4f1c0c1bf62e41fdcab.p', 'rb'))

if not isinstance(data, dict):
    data = {'rate': data}

# Flatten any array-like argument into a single scalar value
fixed = {}
for k, v in data.items():
    if isinstance(v, (list, tuple)):
        v = np.asarray(v)
    if isinstance(v, np.ndarray) and v.size > 0:
        v = v.reshape(-1)[0]
    fixed[k] = v

# Ensure rate is a valid float scalar within [0, 1]
if 'rate' in fixed:
    rate = float(fixed['rate'])
    fixed['rate'] = min(max(rate, 0.0), 1.0)

tensorflow.keras.layers.SpatialDropout2D(**fixed)