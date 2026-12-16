import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745cff99f1ffc10f8d0ec9bd5ee1838a8bf1ecc5.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], (int, float, np.floating, np.integer)):
    rate = float(data['rate'])
    if not (0.0 <= rate <= 1.0):
        data['rate'] = rate / 1e9 if rate > 1 else 0.0

tensorflow.keras.layers.Dropout(**data)