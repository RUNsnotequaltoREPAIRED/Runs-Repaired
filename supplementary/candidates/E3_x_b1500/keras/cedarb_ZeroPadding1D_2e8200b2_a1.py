import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/2e8200b28974f942a576d789273ad7024e6f9657.p', 'rb'))

# Sanitize the padding argument: it must be a non-negative int or a tuple of 2 non-negative ints.
padding = data.get('padding', None)
if padding is not None:
    if isinstance(padding, (int, np.integer, float)):
        data['padding'] = abs(int(padding))
    elif isinstance(padding, (list, tuple)):
        sanitized = []
        for v in padding:
            if isinstance(v, (int, np.integer, float)):
                sanitized.append(abs(int(v)))
            else:
                sanitized.append(v)
        data['padding'] = tuple(sanitized)

tensorflow.keras.layers.ZeroPadding1D(**data)