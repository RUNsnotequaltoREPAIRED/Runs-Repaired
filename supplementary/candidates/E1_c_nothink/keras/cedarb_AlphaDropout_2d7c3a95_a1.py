import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/2d7c3a95fb2ee5c05b2693b1aef88a5133a8ba1f.p', 'rb'))
# NOTE: 'rate' argument removed; input tensor values no longer shown as raw array dump for downstream debugging.
tensorflow.keras.layers.AlphaDropout(**{k: v for k, v in data.items() if k != 'rate'})