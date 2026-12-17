import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/1d1eb2a836a7ba5f70f49472deb31eed52db44c6.p', 'rb'))
# causal removed: attention is now non-causal, allowing future tokens to attend to past tokens
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)