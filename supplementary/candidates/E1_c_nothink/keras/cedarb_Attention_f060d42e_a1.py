import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/f060d42e0fba3d92f5aaee73235b74f28a76dbb6.p', 'rb'))
# 'causal' removed: if it set masked/attention layout behavior, downstream users must handle causal masking explicitly
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)