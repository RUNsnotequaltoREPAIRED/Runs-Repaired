import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/b5998b3f8c15d97bb871aacb328a8985e17e083e.p', 'rb'))

# Sanitize the `size` argument so it is a tuple of 2 positive Python integers
size = data.get('size', (2, 2))
if size is None:
    size = (2, 2)

if isinstance(size, (int, np.integer)) and not isinstance(size, bool):
    size = (int(size), int(size))
elif isinstance(size, (list, tuple)):
    size = tuple(int(v) if isinstance(v, (int, np.integer)) else int(v) for v in size)
    if len(size) == 1:
        size = (size[0], size[0])
else:
    size = (int(size), int(size))

size = tuple(abs(v) for v in size)
size = tuple(v if v > 0 else 1 for v in size)
data['size'] = size

tensorflow.keras.layers.UpSampling2D(**data)