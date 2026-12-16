import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/fe5976253360d6aa4cf642f1efa9136ac0b551f7.p', 'rb'))
# NOTE: invalid `rate` removed; default rate (0.5) now applies, changing dropout strength from the original intended value
tensorflow.keras.layers.SpatialDropout1D(**data)