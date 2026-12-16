import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/ab1e4af4fa1b221dde3f26082a9037991d0f9c87.p', 'rb'))

size = data.get('size', (2, 2))
if isinstance(size, (list, tuple, np.ndarray)):
    size = tuple(int(abs(int(v))) if int(v) != 0 else 1 for v in size)
elif isinstance(size, (int, np.integer)):
    size = int(abs(int(size))) if int(size) != 0 else 1
data['size'] = size

tensorflow.keras.layers.UpSampling2D(**data)