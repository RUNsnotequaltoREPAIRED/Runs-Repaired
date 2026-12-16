import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/dfc78222ae1a4901fcb8d33b7f446daa3415a9ed.p', 'rb'))

# 'alpha' is the deprecated alias of 'negative_slope'. LeakyReLU requires a
# non-None, non-negative float slope, so sanitize the value before use.
if 'alpha' in data:
    slope = data.pop('alpha')
elif 'negative_slope' in data:
    slope = data.pop('negative_slope')
else:
    slope = 0.3

try:
    slope = float(slope)
except (TypeError, ValueError):
    slope = 0.3

if slope < 0:
    slope = abs(slope)

data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)