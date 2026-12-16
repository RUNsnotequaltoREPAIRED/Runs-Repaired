import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/ff0192533cc6dd005bde4ff8453a2a7f58387384.p', 'rb'))
# noise_shape removed: AlphaDropout does not accept a custom noise shape; masking is now uniform across all input dimensions.
data.pop('noise_shape', None)
tensorflow.keras.layers.AlphaDropout(**data)