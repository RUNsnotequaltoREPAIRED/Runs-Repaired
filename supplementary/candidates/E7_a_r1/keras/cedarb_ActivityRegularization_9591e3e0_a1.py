import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9591e3e0044a371988f4d2664250a48c3f4ae20a.p', 'rb'))
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        value = float(data[key])
        if value < 0:
            value = 0.0
        data[key] = value
tensorflow.keras.layers.ActivityRegularization(**data)