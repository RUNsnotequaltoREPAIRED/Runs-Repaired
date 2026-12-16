import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/45f9a4efd4ab13a3dd119dd929c4f99540619d59.p', 'rb'))

for key in ('l1', 'l2'):
    if key in data:
        value = data[key]
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if value < 0:
            data[key] = abs(value)

tensorflow.keras.layers.ActivityRegularization(**data)