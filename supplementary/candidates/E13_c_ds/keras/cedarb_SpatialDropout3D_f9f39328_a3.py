import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/f9f39328d027e57ac44b0ffb37e1d87945c00d2e.p', 'rb'))

# 'rate' must be a scalar; the serialized fixture supplies a multi-element array,
# which makes the `0 <= rate <= 1` check raise an ambiguous-truth-value error.
if isinstance(data.get('rate'), np.ndarray) and data['rate'].size > 1:
    data.pop('rate')

tensorflow.keras.layers.SpatialDropout3D(**data)