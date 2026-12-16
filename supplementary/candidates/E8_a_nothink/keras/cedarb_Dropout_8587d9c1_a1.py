import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8587d9c1ddf8fada6bb625947275753ed6034982.p', 'rb'))

# Sanitize arguments: convert numpy arrays to scalars where needed
if isinstance(data, dict):
    cleaned = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            v = v.item() if v.size == 1 else float(np.ravel(v)[0])
        if isinstance(v, np.generic):
            v = v.item()
        cleaned[k] = v
    data = cleaned
    if 'rate' in data and not (0 <= data['rate'] <= 1):
        data['rate'] = min(max(float(data['rate']), 0.0), 1.0)
    if 'seed' in data and isinstance(data['seed'], (np.floating, float)):
        data['seed'] = int(data['seed'])
    if 'noise_shape' in data and isinstance(data['noise_shape'], (list, tuple, np.ndarray)):
        noise_shape = data['noise_shape']
        data['noise_shape'] = [int(d) for d in np.ravel(noise_shape) if np.asarray(d).size > 0] or None
        if data['noise_shape'] is None:
            del data['noise_shape']

tensorflow.keras.layers.Dropout(**data)