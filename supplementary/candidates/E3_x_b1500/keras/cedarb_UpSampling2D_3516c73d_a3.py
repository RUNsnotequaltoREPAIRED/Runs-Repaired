import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/3516c73df69c69e2b9341fabdda2df5e5a26812b.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size))
    else:
        try:
            size = tuple(int(s) for s in size)
        except TypeError:
            size = (2, 2)
    size = tuple(s if isinstance(s, int) and s > 0 else 1 for s in size)
    data['size'] = size

tensorflow.keras.layers.UpSampling2D(**data)