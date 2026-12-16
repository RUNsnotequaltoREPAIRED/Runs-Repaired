import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ReLU/0062bf669adc3ecb1c084c726b19f71019298230.p', 'rb'))

def sanitize(value):
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.item() if value.dtype != object else (value.item() if value.size else value)
        return value
    return value

for key, value in data.items():
    data[key] = sanitize(value)

if 'threshold' in data and isinstance(data['threshold'], np.ndarray) and data['threshold'].size > 1:
    data['threshold'] = float(data['threshold'].flatten()[0])

tensorflow.keras.layers.ReLU(**data)