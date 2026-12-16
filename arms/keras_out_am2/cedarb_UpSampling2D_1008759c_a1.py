import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/1008759c264ab75557634d6cc390f413aa36b08c.p', 'rb'))
if 'size' in data:
    size = data['size']
    if isinstance(size, (tuple, list)):
        sanitized = []
        for s in size:
            val = int(s)
            if val <= 0 or val > 100:
                val = 2
            sanitized.append(val)
        data['size'] = tuple(sanitized)
    else:
        val = int(size)
        if val <= 0 or val > 100:
            val = 2
        data['size'] = val
tensorflow.keras.layers.UpSampling2D(**data)