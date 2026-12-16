import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/3e0dda59661e8e400f4d1b8a62497da6def15e82.p', 'rb'))
# 'causal' removed: unsupported by AdditiveAttention; no time-major/layout semantics were affected.
del data['causal']
tensorflow.keras.layers.AdditiveAttention(**data)