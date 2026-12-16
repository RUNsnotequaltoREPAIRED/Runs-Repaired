import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8587d9c1ddf8fada6bb625947275753ed6034982.p', 'rb'))

if 'rate' in data:
    rate = data['rate']
    if not isinstance(rate, (int, float)) or rate < 0 or rate > 1:
        data['rate'] = 0.5

tensorflow.keras.layers.Dropout(**data)