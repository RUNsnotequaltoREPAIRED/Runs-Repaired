import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/f90ea49bc81a31a9f4acdbbfc7124b9585f4d68c.p', 'rb'))

# Sanitize invalid slope values (None, negative, or non-finite) for LeakyReLU
for key in ('negative_slope', 'alpha'):
    if key in data:
        val = data[key]
        if (val is None
                or (isinstance(val, (int, float, np.floating)) and (val < 0 or not np.isfinite(val)))):
            data[key] = 0.3

tensorflow.keras.layers.LeakyReLU(**data)