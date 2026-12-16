import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/75613b4a075d2e9cd0530de286adca4e43b2ceb0.p', 'rb'))

if 'size' in data:
    size = data['size']
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(max(1, int(s)) if not isinstance(s, int) or s <= 0 else s for s in size)
    elif isinstance(size, (int, np.integer)):
        data['size'] = max(1, int(size))

tensorflow.keras.layers.UpSampling3D(**data)