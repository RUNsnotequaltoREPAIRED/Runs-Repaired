import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/7680833b7a81abb6119853e795288b01bc70eccd.p', 'rb'))

for key in ('l1', 'l2'):
    if key in data:
        try:
            val = float(data[key])
        except (TypeError, ValueError):
            continue
        if np.isnan(val) or np.isneginf(val) or val < 0:
            data[key] = 0.0
        else:
            data[key] = val

tensorflow.keras.layers.ActivityRegularization(**data)