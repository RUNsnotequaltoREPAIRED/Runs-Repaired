import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c86ca99195be8152480bb1918cb5ec4f4045b00b.p', 'rb'))

for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        val = float(data[key])
        if np.isnan(val) or np.isinf(val) or val < 0:
            data[key] = 0.0
        else:
            data[key] = val

tensorflow.keras.layers.ActivityRegularization(**data)