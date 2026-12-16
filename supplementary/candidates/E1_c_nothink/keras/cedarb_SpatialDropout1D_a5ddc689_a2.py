import pickle
import tensorflow
# NOTE: original 'rate' argument was an array-like value and has been removed; the layer now uses its default dropout rate of 0.0, so downstream code must account for no spatial dropout being applied.
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a5ddc689419c9578ae64091e294e140853a095df.p', 'rb'))
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)