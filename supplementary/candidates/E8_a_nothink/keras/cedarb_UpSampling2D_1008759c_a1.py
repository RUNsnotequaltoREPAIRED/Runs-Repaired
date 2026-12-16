import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/1008759c264ab75557634d6cc390f413aa36b08c.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size))
    else:
        size = tuple(int(s) for s in size)
    if len(size) != 2 or any(s <= 0 for s in size):
        size = (2, 2)
    data['size'] = size

tensorflow.keras.layers.UpSampling2D(**data)