import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/67370e34960e8fa767cac24ea85da8080de9df15.p', 'rb'))

# Sanitize arguments: unwrap list/tuple values and ensure `rate` is a valid float
if isinstance(data, dict):
    sanitized = {}
    for key, value in data.items():
        if key == 'rate':
            if isinstance(value, (list, tuple)):
                value = value[0] if len(value) > 0 else 0.5
            if value is None:
                value = 0.5
            value = float(value)
            if not (0.0 <= value <= 1.0):
                value = 0.5
            sanitized[key] = value
        else:
            sanitized[key] = value
    data = sanitized

tensorflow.keras.layers.SpatialDropout3D(**data)