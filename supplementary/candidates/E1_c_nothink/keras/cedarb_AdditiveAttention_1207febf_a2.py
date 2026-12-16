import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/1207febf707e45f966d69720434316e61edb893d.p', 'rb'))
# 'causal' removed: not supported by AdditiveAttention; masking/causal behavior must be handled via explicit mask, so downstream layout assumptions relying on causal alignment no longer hold.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)