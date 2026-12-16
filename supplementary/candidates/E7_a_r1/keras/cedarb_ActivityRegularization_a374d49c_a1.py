import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/a374d49c923a7d4efec7ca3b41709e58a5996074.p', 'rb'))

# Sanitize regularizer strength arguments so they are valid non-negative floats
for key in ('l1', 'l2'):
    if key in data:
        try:
            value = float(data[key])
        except (TypeError, ValueError):
            value = 0.0
        if not np.isfinite(value) or value < 0.0:
            value = 0.0
        data[key] = value

tensorflow.keras.layers.ActivityRegularization(**data)