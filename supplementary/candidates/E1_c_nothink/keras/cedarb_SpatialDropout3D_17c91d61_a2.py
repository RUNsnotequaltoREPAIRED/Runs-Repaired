import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/17c91d61cc97243d874d3e696075b16490cb904b.p', 'rb'))
# 'rate' was removed: it was an ambiguous array (truth-value error); a scalar rate in [0,1] is required by downstream dropout logic
del data['rate']
tensorflow.keras.layers.SpatialDropout3D(**data)