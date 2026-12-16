import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/0ecfc26882a23eb484e6ad1edb7285ba68116403.p', 'rb'))

# `alpha` is deprecated; map it to the new argument name `negative_slope`
if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')

# LeakyReLU requires a non-negative float for negative_slope
slope = data.get('negative_slope')
if slope is None:
    data['negative_slope'] = 0.0
else:
    slope = float(slope)
    if slope < 0:
        slope = abs(slope)
    data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)