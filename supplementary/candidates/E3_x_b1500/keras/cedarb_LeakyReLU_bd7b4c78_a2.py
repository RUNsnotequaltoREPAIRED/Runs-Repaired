import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/bd7b4c78cbe641aca3fb2ba89dae80f47c2e652f.p', 'rb'))

if 'negative_slope' in data:
    slope = data['negative_slope']
    if slope is None or not isinstance(slope, (int, float, np.integer, np.floating)) or not np.isfinite(slope):
        slope = 0.3
    elif slope < 0:
        slope = abs(float(slope))
    data['negative_slope'] = float(slope)

tensorflow.keras.layers.LeakyReLU(**data)