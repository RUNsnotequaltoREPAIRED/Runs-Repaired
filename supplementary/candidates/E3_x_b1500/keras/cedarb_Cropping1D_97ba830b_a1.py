import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/97ba830bb8525d5c0d84c53117719058417407e1.p', 'rb'))

if 'cropping' in data and data['cropping'] is not None:
    cropping = data['cropping']
    if isinstance(cropping, (int, float)):
        cropping = (int(cropping), int(cropping))
    elif isinstance(cropping, (list, tuple)):
        cropping = tuple(int(v) for v in cropping)
    else:
        cropping = (1, 1)
    if len(cropping) == 1:
        cropping = (cropping[0], cropping[0])
    elif len(cropping) != 2:
        cropping = (1, 1)
    cropping = tuple(max(0, v) for v in cropping)
    data['cropping'] = cropping

tensorflow.keras.layers.Cropping1D(**data)