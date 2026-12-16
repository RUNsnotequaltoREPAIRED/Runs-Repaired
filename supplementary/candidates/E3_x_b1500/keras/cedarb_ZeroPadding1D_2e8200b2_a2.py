import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/2e8200b28974f942a576d789273ad7024e6f9657.p', 'rb'))

if 'padding' in data and data['padding'] is not None:
    padding = data['padding']
    if isinstance(padding, (int, np.integer)):
        if padding < 0:
            data['padding'] = int(abs(padding))
    elif isinstance(padding, (list, tuple)):
        sanitized = []
        for v in padding:
            if isinstance(v, (int, np.integer)) and v < 0:
                sanitized.append(int(abs(v)))
            else:
                sanitized.append(v)
        data['padding'] = tuple(sanitized)

tensorflow.keras.layers.ZeroPadding1D(**data)