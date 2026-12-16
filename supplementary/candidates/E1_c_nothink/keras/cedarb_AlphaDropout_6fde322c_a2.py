import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/6fde322c2ad64f8f89f765ad6f1b10be802d3198.p', 'rb'))
# Note: 'seed' argument removed; downstream reproducibility behavior may differ without a fixed seed.
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)