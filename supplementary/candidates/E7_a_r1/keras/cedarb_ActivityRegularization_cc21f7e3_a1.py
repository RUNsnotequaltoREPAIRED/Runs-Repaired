import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cc21f7e3bc5d4f6222fbf374db95cfec633529b5.p', 'rb'))

# Sanitize regularizer strength arguments: keras requires non-negative floats.
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        try:
            val = float(data[key])
        except (TypeError, ValueError):
            continue
        if val < 0:
            data[key] = 0.0

tensorflow.keras.layers.ActivityRegularization(**data)