import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/1008759c264ab75557634d6cc390f413aa36b08c.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (tuple, list)):
        sanitized = []
        for v in size:
            v = int(v)
            if v <= 0 or v > 1000:
                v = 2
            sanitized.append(v)
        data['size'] = tuple(sanitized)
    else:
        v = int(size)
        if v <= 0 or v > 1000:
            v = 2
        data['size'] = v

tensorflow.keras.layers.UpSampling2D(**data)