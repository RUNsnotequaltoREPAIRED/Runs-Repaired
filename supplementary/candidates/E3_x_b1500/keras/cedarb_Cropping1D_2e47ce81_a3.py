import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/2e47ce811382a305516f5cf3ea6f647a3a08e014.p', 'rb'))

# Sanitize the 'cropping' argument so it is a valid non-negative int or
# tuple of 2 non-negative ints, as required by Cropping1D.
if 'cropping' in data and data['cropping'] is not None:
    c = data['cropping']
    if isinstance(c, (tuple, list)):
        c = tuple(max(0, int(v)) for v in c)
    elif isinstance(c, (int, float, np.integer, np.floating)):
        c = max(0, int(c))
    else:
        c = 0
    data['cropping'] = c
else:
    data['cropping'] = 0

tensorflow.keras.layers.Cropping1D(**data)