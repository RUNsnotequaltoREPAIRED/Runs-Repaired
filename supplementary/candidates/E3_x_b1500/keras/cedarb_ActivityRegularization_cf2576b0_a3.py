import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/cf2576b0683094fcb5cda36dc24753166048f3dc.p', 'rb'))

# Sanitize invalid (negative) regularizer arguments: clamp to 0.0
for key in ('l1', 'l2'):
    if key in data:
        value = data[key]
        if value is not None:
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if value < 0:
                data[key] = 0.0

tensorflow.keras.layers.ActivityRegularization(**data)