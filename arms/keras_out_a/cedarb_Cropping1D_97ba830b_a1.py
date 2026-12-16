import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/97ba830bb8525d5c0d84c53117719058417407e1.p', 'rb'))

if 'cropping' in data and data['cropping'] is not None:
    cropping = data['cropping']
    if isinstance(cropping, (int, np.integer)):
        data['cropping'] = (max(int(cropping), 0), max(int(cropping), 0))
    elif isinstance(cropping, (tuple, list)):
        data['cropping'] = tuple(max(int(c), 0) for c in cropping)
    else:
        data['cropping'] = (0, 0)
else:
    data['cropping'] = (1, 1)

tensorflow.keras.layers.Cropping1D(**data)