import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ZeroPadding1D/2e8200b28974f942a576d789273ad7024e6f9657.p', 'rb'))
# Removed invalid `padding` argument (negative value rejected by Keras); the layer now uses its default padding=(1, 1), so downstream users get sequences 2 timesteps longer (1 zero-padded step on each side).
data.pop('padding', None)
tensorflow.keras.layers.ZeroPadding1D(**data)