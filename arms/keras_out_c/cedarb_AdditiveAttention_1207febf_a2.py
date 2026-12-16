import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/1207febf707e45f966d69720434316e61edb893d.p', 'rb'))
# 'causal' removed: unsupported by AdditiveAttention; downstream users must apply a causal (past-only) attention mask themselves if causal behavior is required.
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)