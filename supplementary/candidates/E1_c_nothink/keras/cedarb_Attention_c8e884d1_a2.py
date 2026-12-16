import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/c8e884d1a08abf237dbf4d00192a93a38d90a809.p', 'rb'))
# Removed argument 'causal': layer uses a value (44311) that is not supported; the Attention layer will use its default (non-causal) attention semantics, meaning no causal masking is applied.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)