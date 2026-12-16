import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c86ca99195be8152480bb1918cb5ec4f4045b00b.p', 'rb'))
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        try:
            val = float(data[key])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(val) or val < 0:
            val = 0.0
        data[key] = val
tensorflow.keras.layers.ActivityRegularization(**data)