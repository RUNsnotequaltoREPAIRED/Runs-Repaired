import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/2e8200b28974f942a576d789273ad7024e6f9657.p', 'rb'))
if 'padding' in data and data['padding'] is not None:
    p = data['padding']
    if isinstance(p, (int, np.integer)):
        data['padding'] = abs(int(p))
    elif isinstance(p, (tuple, list)):
        data['padding'] = tuple(
            abs(int(x)) if isinstance(x, (int, np.integer)) else x
            for x in p
        )
tensorflow.keras.layers.ZeroPadding1D(**data)