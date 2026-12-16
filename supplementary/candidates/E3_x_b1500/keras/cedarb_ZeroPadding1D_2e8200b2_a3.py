import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/2e8200b28974f942a576d789273ad7024e6f9657.p', 'rb'))

if 'padding' in data and data['padding'] is not None:
    p = data['padding']
    if isinstance(p, (int, float, np.integer, np.floating)):
        data['padding'] = max(int(p), 0)
    elif isinstance(p, (tuple, list)):
        data['padding'] = tuple(
            max(int(v), 0) if isinstance(v, (int, float, np.integer, np.floating)) else v
            for v in p
        )

tensorflow.keras.layers.ZeroPadding1D(**data)