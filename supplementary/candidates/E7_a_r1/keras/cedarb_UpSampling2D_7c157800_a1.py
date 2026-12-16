import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/7c157800c4ba73e560f80b34da65f9a64068e1f1.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (list, tuple)):
        fixed = []
        for v in size:
            v = int(v)
            if v <= 0:
                v = 1
            fixed.append(v)
        data['size'] = tuple(fixed)
    else:
        v = int(size)
        if v <= 0:
            v = 1
        data['size'] = v

tensorflow.keras.layers.UpSampling2D(**data)