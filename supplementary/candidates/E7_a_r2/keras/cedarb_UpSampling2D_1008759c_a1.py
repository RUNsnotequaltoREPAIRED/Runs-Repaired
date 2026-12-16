import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/1008759c264ab75557634d6cc390f413aa36b08c.p', 'rb'))

size = data.get('size', 2)
if isinstance(size, (list, tuple, np.ndarray)):
    size = list(np.atleast_1d(size))
    if len(size) == 2 and all(np.isscalar(s) and int(s) > 0 for s in size):
        size = tuple(int(s) for s in size)
    else:
        size = (2, 2)
elif np.isscalar(size) and int(size) > 0:
    size = int(size)
else:
    size = 2
data['size'] = size

tensorflow.keras.layers.UpSampling2D(**data)