import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/c8e884d1a08abf237dbf4d00192a93a38d90a809.p', 'rb'))
data.pop('causal', None)
# NOTE: 'causal' removed; downstream code must not assume causal masking was applied.
tensorflow.keras.layers.Attention(**data)