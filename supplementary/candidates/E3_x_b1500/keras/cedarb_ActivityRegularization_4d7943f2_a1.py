import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/4d7943f2d9709433a9940495f5b7584548f3b273.p', 'rb'))

for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        val = float(data[key])
        if val < 0:
            data[key] = 0.0

tensorflow.keras.layers.ActivityRegularization(**data)