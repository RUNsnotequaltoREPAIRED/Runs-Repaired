import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/ab6324339c9d97bf9c914f821cb46515de654b58.p', 'rb'))

for key in ('l1', 'l2'):
    if key in data and data[key] is not None and isinstance(data[key], (int, float, np.floating)) and data[key] < 0:
        data[key] = abs(float(data[key]))

tensorflow.keras.layers.ActivityRegularization(**data)