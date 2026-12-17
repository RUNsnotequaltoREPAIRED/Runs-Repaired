import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/1207febf707e45f966d69720434316e61edb893d.p', 'rb'))
# causal removed: downstream users must apply causal masking manually since the layer no longer enforces future-token masking
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)