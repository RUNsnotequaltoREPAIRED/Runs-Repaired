import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/4122c8d35bfbe5fb06e1552adf4dec136f690931.p', 'rb'))
# causal removed: attention is now non-causal, allowing each position to attend to all positions including future timesteps
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)