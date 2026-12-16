import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/ab6324339c9d97bf9c914f821cb46515de654b58.p', 'rb'))

# Sanitize regularization arguments: Keras requires non-negative finite floats
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        val = float(data[key])
        if not np.isfinite(val) or val < 0:
            val = 0.0
        data[key] = val

tensorflow.keras.layers.ActivityRegularization(**data)