import pickle
import numpy as np
import tensorflow

path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/2a754f7ffd2be066903b8e9dd7aafb2e707abf0e.p'
data = pickle.load(open(path, 'rb'))

if not isinstance(data, dict):
    data = {}

# Keep only arguments that tf.keras.layers.AlphaDropout actually accepts
allowed = {'rate', 'noise_shape', 'seed'}
data = {k: v for k, v in data.items() if k in allowed}

# Sanitize rate -> scalar float in [0, 1]
if 'rate' not in data:
    data['rate'] = 0.5
else:
    try:
        data['rate'] = float(np.asarray(data['rate']).ravel()[0])
    except Exception:
        data['rate'] = 0.5
data['rate'] = min(max(data['rate'], 0.0), 1.0)

# Sanitize noise_shape -> flat list of small positive ints (avoid int32 overflow)
if data.get('noise_shape') is not None:
    try:
        ns = np.asarray(data['noise_shape']).ravel().astype(np.int64)
        if ns.size == 0:
            data['noise_shape'] = None
        else:
            data['noise_shape'] = [int(min(max(int(d), 1), 4)) for d in ns]
    except Exception:
        data['noise_shape'] = None

# Sanitize seed -> plain int
if data.get('seed') is not None:
    try:
        data['seed'] = int(np.asarray(data['seed']).ravel()[0])
    except Exception:
        data['seed'] = None

tensorflow.keras.layers.AlphaDropout(**data)