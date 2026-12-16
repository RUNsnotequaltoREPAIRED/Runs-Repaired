import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/97ba830bb8525d5c0d84c53117719058417407e1.p', 'rb'))

# Sanitize the `cropping` argument: it must be a non-negative int
# or a tuple/list of 2 non-negative ints.
if 'cropping' in data and data['cropping'] is not None:
    c = data['cropping']
    if isinstance(c, (tuple, list)):
        c = tuple(int(abs(int(v))) for v in c)
    elif isinstance(c, (int, float, np.integer, np.floating)) and not isinstance(c, bool):
        c = int(abs(int(c)))
    else:
        c = (1, 1)
    data['cropping'] = c

tensorflow.keras.layers.Cropping1D(**data)