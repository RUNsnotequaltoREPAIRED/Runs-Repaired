import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/1008759c264ab75557634d6cc390f413aa36b08c.p', 'rb'))

# Sanitize the 'size' argument: must be a tuple of 2 positive integers
if 'size' in data:
    size = data['size']
    if isinstance(size, (list, tuple, np.ndarray)):
        size = list(size)
        sanitized = []
        for v in size[:2]:
            try:
                v = int(v)
            except (TypeError, ValueError):
                v = 2
            if v <= 0:
                v = 2
            sanitized.append(v)
        while len(sanitized) < 2:
            sanitized.append(2)
        size = tuple(sanitized)
    else:
        try:
            v = int(size)
        except (TypeError, ValueError):
            v = 2
        if v <= 0:
            v = 2
        size = (v, v)
    data['size'] = size

tensorflow.keras.layers.UpSampling2D(**data)