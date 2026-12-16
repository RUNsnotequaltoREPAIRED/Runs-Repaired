import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/5b7ec2f6bc0d02950f46aa4ea50fcfa228578b3c.p', 'rb'))

# Sanitize regularizer arguments: Keras requires non-negative floats for l1/l2.
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        try:
            val = float(data[key])
        except (TypeError, ValueError):
            continue
        if np.isnan(val) or np.isinf(val):
            data[key] = 0.0
        elif val < 0:
            data[key] = 0.0

tensorflow.keras.layers.ActivityRegularization(**data)