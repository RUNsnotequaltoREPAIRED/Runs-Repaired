import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/91220284222caa21b4c977ad508ad31ec745bf9a.p', 'rb'))
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (int, float, np.floating, np.integer)):
        if rate < 0 or rate > 1:
            data['rate'] = 0.5
tensorflow.keras.layers.Dropout(**data)