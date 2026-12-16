import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/a374d49c923a7d4efec7ca3b41709e58a5996074.p', 'rb'))
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        val = float(data[key])
        if val < 0 or np.isnan(val):
            data[key] = 0.0
tensorflow.keras.layers.ActivityRegularization(**data)