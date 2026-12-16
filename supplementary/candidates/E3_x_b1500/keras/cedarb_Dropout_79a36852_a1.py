import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3685230b751a9df7b769569c685fc70c415de.p', 'rb'))


def sanitize(key, value):
    if isinstance(value, np.ndarray):
        if key == 'noise_shape':
            return tuple(int(v) for v in np.ravel(value))
        flat = np.ravel(value)
        return flat[0].item() if flat.size > 0 else 0.0
    if isinstance(value, (list, tuple)) and key == 'noise_shape':
        return tuple(int(v) for v in value)
    if isinstance(value, (list, tuple)) and len(value) > 0:
        return value[0]
    return value


cleaned = {}
for key, value in data.items():
    value = sanitize(key, value)
    if key == 'rate':
        value = float(np.clip(float(value), 0.0, 1.0))
    if key == 'seed':
        value = int(value)
    cleaned[key] = value

tensorflow.keras.layers.Dropout(**cleaned)