import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8dcb7c5fc41866a9c03706706090d8e72a36f900.p', 'rb'))

rate = data.get('rate', None)
if not isinstance(rate, (int, float, np.floating, np.integer)) or isinstance(rate, bool) or not (0.0 <= float(rate) <= 1.0):
    data['rate'] = 0.5

tensorflow.keras.layers.Dropout(**data)