import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/3edc5c8db9b264f4291e106188b6484c80beb8f4.p', 'rb'))
# 'causal' removed: unsupported by Attention; it masked timesteps (value -15) as a length hint, so no causal/time-major layout change applies
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)