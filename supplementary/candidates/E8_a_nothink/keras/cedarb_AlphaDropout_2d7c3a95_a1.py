import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/2d7c3a95fb2ee5c05b2693b1aef88a5133a8ba1f.p', 'rb'))

cleaned = {}
for k, v in data.items():
    if isinstance(v, (np.generic,)):
        v = v.item()
    elif isinstance(v, np.ndarray) and v.size == 1:
        v = v.item()
    cleaned[k] = v

try:
    tensorflow.keras.layers.AlphaDropout(**cleaned)
except TypeError:
    cleaned.pop('input_shape', None)
    layer = tensorflow.keras.layers.AlphaDropout(**cleaned)
    layer(np.zeros((1,) + tuple(cleaned.get('input_shape', (32, 32, 3))), dtype=np.float32))