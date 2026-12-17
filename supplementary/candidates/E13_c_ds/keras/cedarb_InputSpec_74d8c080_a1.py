import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/74d8c0808be09f18737eb2bab7bca570d071c87e.p', 'rb'))
data.pop('shape', None)
tensorflow.keras.layers.InputSpec(**data)