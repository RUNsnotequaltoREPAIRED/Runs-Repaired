import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/91220284222caa21b4c977ad508ad31ec745bf9a.p', 'rb'))
if 'rate' in data:
    try:
        r = float(data['rate'])
    except (TypeError, ValueError):
        r = 0.5
    if not np.isfinite(r) or r < 0 or r > 1:
        r = min(max(r if np.isfinite(r) else 0.5, 0.0), 1.0)
    data['rate'] = r
tensorflow.keras.layers.Dropout(**data)