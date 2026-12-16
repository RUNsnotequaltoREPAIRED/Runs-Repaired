import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9591e3e0044a371988f4d2664250a48c3f4ae20a.p', 'rb'))
# Removed 'l2' (negative value rejected by validator); no layout semantics affected.
data.pop('l2', None)
tensorflow.keras.layers.ActivityRegularization(**data)