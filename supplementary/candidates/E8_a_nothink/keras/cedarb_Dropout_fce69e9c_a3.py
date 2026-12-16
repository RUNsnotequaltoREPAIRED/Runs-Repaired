import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fce69e9c0c3a4d920c08bccb2709315e39c7403b.p', 'rb'))
if 'rate' in data:
    data['rate'] = min(max(float(data['rate']), 0.0), 0.99)
tensorflow.keras.layers.Dropout(**data)