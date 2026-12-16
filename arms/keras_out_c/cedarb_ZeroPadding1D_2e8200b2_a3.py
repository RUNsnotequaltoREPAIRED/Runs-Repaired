import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/2e8200b28974f942a576d789273ad7024e6f9657.p', 'rb'))
# NOTE: `padding` removed (invalid negative value); the layer now applies the default (1, 1) padding, so downstream users will observe a different output sequence length.
data.pop('padding', None)
tensorflow.keras.layers.ZeroPadding1D(**data)