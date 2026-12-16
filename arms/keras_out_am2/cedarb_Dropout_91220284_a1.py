import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/91220284222caa21b4c977ad508ad31ec745bf9a.p', 'rb'))
if 'rate' in data:
    data['rate'] = min(max(float(data['rate']), 0.0), 0.999)
tensorflow.keras.layers.Dropout(**data)