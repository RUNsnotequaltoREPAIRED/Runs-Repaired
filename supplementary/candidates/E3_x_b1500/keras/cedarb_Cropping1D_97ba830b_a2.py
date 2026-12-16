import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/97ba830bb8525d5c0d84c53117719058417407e1.p', 'rb'))

# Sanitize the `cropping` argument so it is a tuple of 2 non-negative ints.
if 'cropping' in data and data['cropping'] is not None:
    cropping = data['cropping']
    if isinstance(cropping, (int, np.integer)):
        cropping = (int(cropping),)
    elif isinstance(cropping, (list, tuple)):
        cropping = tuple(int(x) for x in cropping)
    else:
        cropping = ()
    if len(cropping) == 0:
        cropping = (0, 0)
    elif len(cropping) == 1:
        cropping = (cropping[0], cropping[0])
    elif len(cropping) > 2:
        cropping = (cropping[0], cropping[1])
    # Clamp negative values to 0 (cropping must be >= 0)
    cropping = tuple(max(0, x) for x in cropping)
    data['cropping'] = cropping
else:
    data['cropping'] = (0, 0)

tensorflow.keras.layers.Cropping1D(**data)