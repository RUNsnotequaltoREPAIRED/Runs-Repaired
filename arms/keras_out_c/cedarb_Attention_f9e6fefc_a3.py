import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/f9e6fefc556b64f5d1fc2bafebd6d44be776ff9f.p', 'rb'))
# NOTE: unsupported 'causal' argument removed; the layer now performs full (bidirectional) attention over the sequence instead of masking future timesteps — downstream users requiring causal decoding must re-apply masking externally.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)