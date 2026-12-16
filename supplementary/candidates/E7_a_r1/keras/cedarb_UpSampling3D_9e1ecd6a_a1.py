import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/9e1ecd6a56bcc4f17aa29d31f505275cca12ad98.p', 'rb'))

# Sanitize the `size` argument: it must be a tuple of 3 positive integers.
if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size), int(size))
    else:
        size = tuple(int(v) for v in size)
    # Ensure exactly 3 positive integers (negative values -> positive, zeros -> 1)
    size = tuple(abs(v) if abs(v) > 0 else 1 for v in size)
    if len(size) == 1:
        size = (size[0], size[0], size[0])
    elif len(size) != 3:
        size = (size[0], size[0], size[0]) if size else (1, 1, 1)
    data['size'] = size

tensorflow.keras.layers.UpSampling3D(**data)