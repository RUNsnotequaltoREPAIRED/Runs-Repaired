import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9591e3e0044a371988f4d2664250a48c3f4ae20a.p', 'rb'))

# Keras requires l1/l2 regularizer strengths to be non-negative floats.
# Sanitize any invalid (negative) values before constructing the layer.
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        try:
            value = float(data[key])
        except (TypeError, ValueError):
            continue
        if value < 0:
            value = 0.0
        data[key] = value

tensorflow.keras.layers.ActivityRegularization(**data)