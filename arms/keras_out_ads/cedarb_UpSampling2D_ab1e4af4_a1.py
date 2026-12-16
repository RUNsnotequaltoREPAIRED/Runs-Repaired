import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/ab1e4af4fa1b221dde3f26082a9037991d0f9c87.p', 'rb'))

if 'size' in data:
    size = data['size']
    if isinstance(size, (tuple, list)) and len(size) == 2:
        fixed_size = []
        for s in size:
            try:
                i = int(s)
            except Exception:
                i = 2
            if i <= 0:
                i = max(1, abs(i))
            fixed_size.append(i)
        data['size'] = tuple(fixed_size)
    else:
        data['size'] = (2, 2)

tensorflow.keras.layers.UpSampling2D(**data)