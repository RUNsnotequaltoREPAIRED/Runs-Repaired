import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/92f1a8ccbf218d7b16252dbb329fa4c9f750aa2e.p', 'rb'))

if isinstance(data, dict):
    sanitized = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            v = v.ravel()
            v = float(v[0]) if v.size >= 1 else None
        sanitized[k] = v
    data = sanitized

tensorflow.keras.layers.SpatialDropout2D(**data)