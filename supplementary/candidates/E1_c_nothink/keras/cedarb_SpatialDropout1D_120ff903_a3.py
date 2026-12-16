import pickle
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/120ff903b80797df9e11d28eee2abbd81dab4a54.p', 'rb'))
# 'rate' was removed: it was passed as an array, which cannot be evaluated as a scalar dropout probability.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)