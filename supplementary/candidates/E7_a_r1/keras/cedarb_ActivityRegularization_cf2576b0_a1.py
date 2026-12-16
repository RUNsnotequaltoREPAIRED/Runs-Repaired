import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cf2576b0683094fcb5cda36dc24753166048f3dc.p', 'rb'))
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        value = float(data[key])
        if value < 0:
            value = 0.0
        data[key] = value
tensorflow.keras.layers.ActivityRegularization(**data)