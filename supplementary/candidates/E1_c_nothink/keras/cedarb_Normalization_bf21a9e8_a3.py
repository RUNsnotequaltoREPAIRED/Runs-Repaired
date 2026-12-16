import pickle
import numpy as np
import tensorflow
# Note: 'experimental' path removed; Normalization is accessed via the stable keras.layers namespace (no layout semantics changed)
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.Normalization/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))
tensorflow.keras.layers.Normalization(**data)