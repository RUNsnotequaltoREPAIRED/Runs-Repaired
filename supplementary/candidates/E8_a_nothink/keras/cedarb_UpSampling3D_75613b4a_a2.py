import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/75613b4a075d2e9cd0530de286adca4e43b2ceb0.p', 'rb'))

if 'size' in data:
    size = data['size']
    if isinstance(size, int):
        size = (size,)
    size = tuple(int(v) if (isinstance(v, int) and v > 0) else 1 for v in size)
    while len(size) < 3:
        size = size + (1,)
    size = size[:3]
    data['size'] = size

tensorflow.keras.layers.UpSampling3D(**data)