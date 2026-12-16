import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/2e8200b28974f942a576d789273ad7024e6f9657.p', 'rb'))

# Sanitize the 'padding' argument so it is a valid tuple of 2 non-negative integers
if 'padding' in data:
    p = data['padding']
    if isinstance(p, (int, np.integer)):
        p = max(int(p), 0)
        data['padding'] = (p, p)
    elif isinstance(p, (tuple, list)):
        p = tuple(max(int(v), 0) for v in p)
        if len(p) == 1:
            p = (p[0], p[0])
        data['padding'] = p

tensorflow.keras.layers.ZeroPadding1D(**data)