import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/d194f49c8bdf7057d5389b355824d9c11758edfc.p', 'rb'))
# Note: complex-valued 'shape' entries removed; downstream code should not assume that complex dtype conveyed any valid layout semantics.
data.pop('shape', None)
tensorflow.keras.layers.InputSpec(**data)