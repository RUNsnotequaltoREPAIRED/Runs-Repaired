import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/1008759c264ab75557634d6cc390f413aa36b08c.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size))
    else:
        size = tuple(int(s) for s in size)
    if len(size) == 1:
        size = (size[0], size[0])
    size = tuple(s if s > 0 else 2 for s in size)
    data['size'] = size

tensorflow.keras.layers.UpSampling2D(**data)