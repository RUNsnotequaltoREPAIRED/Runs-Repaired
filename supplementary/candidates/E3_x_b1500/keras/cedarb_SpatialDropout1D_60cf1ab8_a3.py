import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/60cf1ab8664b7da32a66f9853a6a558dbd20fe6f.p', 'rb'))

# Sanitize any single-element numpy arrays into plain Python scalars so that
# layer argument validation (e.g. `if not 0 <= rate <= 1`) works correctly.
for key, value in list(data.items()):
    if isinstance(value, np.ndarray) and value.size == 1:
        data[key] = value.item()
    elif isinstance(value, (list, tuple)) and len(value) == 1:
        item = value[0]
        if isinstance(item, np.ndarray) and item.size == 1:
            data[key] = item.item()
        else:
            data[key] = item

tensorflow.keras.layers.SpatialDropout1D(**data)