import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/91fa6e9fa9ae649139e586dd92dbf7c72a559d70.p', 'rb'))
# Note: 'training' argument removed; AlphaDropout now runs in inference mode by default (no dropout applied).
del data['training']
tensorflow.keras.layers.AlphaDropout(**data)