import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cf2576b0683094fcb5cda36dc24753166048f3dc.p', 'rb'))

if isinstance(data, dict):
    data = dict(data)
    for key in ('l1', 'l2'):
        if key in data and data[key] is not None:
            try:
                value = float(data[key])
            except (TypeError, ValueError):
                continue
            if value < 0:
                data[key] = abs(value)

tensorflow.keras.layers.ActivityRegularization(**data)