import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9166face5d0f93adeb2333cb2492ec3307096fc6.p', 'rb'))

for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        try:
            val = float(data[key])
        except (TypeError, ValueError):
            val = 0.0
        if np.isnan(val) or np.isinf(val) or val < 0:
            val = 0.0
        data[key] = val

tensorflow.keras.layers.ActivityRegularization(**data)