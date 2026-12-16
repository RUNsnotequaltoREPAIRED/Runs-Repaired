import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/2e8200b28974f942a576d789273ad7024e6f9657.p', 'rb'))
if 'padding' in data:
    padding = data['padding']
    if isinstance(padding, (tuple, list)):
        data['padding'] = tuple(max(0, int(p)) for p in padding)
    else:
        data['padding'] = max(0, int(padding))
tensorflow.keras.layers.ZeroPadding1D(**data)