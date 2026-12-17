import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/73c1a2711fcd55284dc6b6b0a5b2506889b5a422.p', 'rb'))
# causal=True was removed: downstream users must apply causal masking manually since the layer no longer enforces it
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)