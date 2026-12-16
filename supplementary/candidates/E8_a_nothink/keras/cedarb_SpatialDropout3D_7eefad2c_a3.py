import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))

# Sanitize arguments so the layer can be constructed successfully.
if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if not (0.0 <= rate < 1.0):
        rate = 0.5
    data['rate'] = rate

# Remove any unexpected non-serializable/invalid arguments.
valid_keys = {'rate', 'noise_shape', 'seed', 'name', 'dtype'}
data = {k: v for k, v in data.items() if k in valid_keys}

tensorflow.keras.layers.SpatialDropout3D(**data)