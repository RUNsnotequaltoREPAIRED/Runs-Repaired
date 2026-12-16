import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/ab6324339c9d97bf9c914f821cb46515de654b58.p', 'rb'))

if isinstance(data, dict):
    for key in ('l1', 'l2'):
        if key in data:
            try:
                value = float(data[key])
                if not np.isfinite(value) or value < 0:
                    data[key] = 0.0
                else:
                    data[key] = value
            except (TypeError, ValueError):
                data[key] = 0.0

tensorflow.keras.layers.ActivityRegularization(**data)