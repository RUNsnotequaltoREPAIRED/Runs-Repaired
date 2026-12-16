import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9166face5d0f93adeb2333cb2492ec3307096fc6.p', 'rb'))

for key in ('l1', 'l2'):
    if key in data:
        value = data[key]
        if value is None:
            data[key] = 0.0
        else:
            try:
                value = float(value)
                if value < 0 or not np.isfinite(value):
                    data[key] = 0.0
                else:
                    data[key] = value
            except (TypeError, ValueError):
                data[key] = 0.0

tensorflow.keras.layers.ActivityRegularization(**data)