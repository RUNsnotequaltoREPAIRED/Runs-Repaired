import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/97ba830bb8525d5c0d84c53117719058417407e1.p', 'rb'))
if 'cropping' in data:
    cropping = data['cropping']
    if isinstance(cropping, int):
        data['cropping'] = (max(cropping, 0), max(cropping, 0))
    elif isinstance(cropping, (tuple, list)):
        data['cropping'] = tuple(max(v, 0) for v in cropping)
tensorflow.keras.layers.Cropping1D(**data)