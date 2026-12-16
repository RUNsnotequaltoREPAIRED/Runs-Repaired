import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/fbd40ab088ba073bc07d3f0f9d1b83f12c6e709e.p', 'rb'))

# Sanitize LeakyReLU arguments: negative_slope must be a non-negative float.
# Also migrate the deprecated 'alpha' argument to 'negative_slope'.
if 'alpha' in data:
    alpha = data.pop('alpha')
    if alpha is None:
        alpha = 0.3
    elif float(alpha) < 0:
        alpha = abs(float(alpha))
    data['negative_slope'] = float(alpha)

if 'negative_slope' in data:
    slope = data['negative_slope']
    if slope is None:
        slope = 0.3
    elif float(slope) < 0:
        slope = abs(float(slope))
    data['negative_slope'] = float(slope)

tensorflow.keras.layers.LeakyReLU(**data)