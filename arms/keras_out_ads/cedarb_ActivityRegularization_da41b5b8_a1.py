import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/da41b5b82dd0b1dec0b37d465c089cedd3cf120f.p', 'rb'))

if isinstance(data, dict):
    data = dict(data)
    for key in ('l1', 'l2'):
        if key in data:
            data[key] = max(0.0, float(data[key]))

tensorflow.keras.layers.ActivityRegularization(**data)